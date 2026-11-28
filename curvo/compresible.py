r"""Navier-Stokes compresible (densidad variable) sobre las mallas de `curvo`, en GPU.

Para transonico y supersonico. Por debajo de M ~ 0.3 manda el incompresible
(`solver.Solver`): aqui no hay precondicionado de bajo Mach.

Variables conservativas `Q = (rho, rho u, rho v, rho E)`, gas ideal. Adimensional
con `rho_inf = 1`, `|U_inf| = 1`, cuerda 1: `p_inf = 1/(gamma M^2)`, `mu_inf = 1/Re`.
Asi `p - p_inf` es la presion cinematica del incompresible y `t*` es el mismo.

Esquema, todo en kernels fundidos (`cp.RawKernel`, un lanzamiento por etapa):

- **flujo no viscoso AUSM+-up** (Liou 2006): sin carbuncle en choques de proa y
  sin disipar la capa limite; reconstruccion MUSCL en primitivas con Van Albada.
- **contornos por celdas fantasma** (2 capas): pared (deslizante en Euler, no
  deslizamiento adiabatica en NS), simetria, corte de estela (la vecina es la
  celda espejo `nx-1-i`), lejano por invariantes de Riemann (los cuatro casos
  sub/supersonico entrada/salida), periodico (costura de la O), extrapolacion.
- **implicito DPLR** (Wright-Candler 1998): Euler atras en pseudo-tiempo con dt
  local, LHS de 1.er orden con disipacion escalar -- su diagonal es escalar
  porque `sum_f A(S_f) = A(sum_f S_f) = 0` por la GCL --, tridiagonal por bloques
  4x4 a lo largo de cada linea eta (un hilo por linea) y relajacion rojo-negro
  entre lineas. En la C las dos columnas espejo del corte son **una sola linea**
  de 2 ny celdas: la rigidez cruza el corte.

Malla: la de `malla.generar_c` (corte + pared), `malla_o.generar_o` (periodica) o
cualquier rectangulo estructurado con `contorno=` explicito.
"""

from __future__ import annotations

import numpy as np

from . import fuerzas as fz
from . import turbulencia as tu
from .malla import DN_MIN_FLOAT32
from .metrica import Metrica

try:
    import cupy as cp
except ImportError:                                 # pragma: no cover
    cp = None

__all__ = ["SolverCompresible", "PARED", "CORTE", "LEJANO", "PERIODICO", "SIMETRIA",
           "EXTRAPOLA", "precision_de_malla", "GAMMA"]

GAMMA = 1.4
PARED, CORTE, LEJANO, PERIODICO, SIMETRIA, EXTRAPOLA = range(6)
EPS_LIMITADOR = 1e-6

_CUDA = r"""
typedef {T} T;
typedef {T}4 T4;
#define make_T4 make_{T}4
#define GM T(1.4)
#define G1 T(0.4)
#define EPS {EPS}

__device__ __forceinline__ void a_prim(const T* q, T* w) {
    T r = q[0], u = q[1] / r, v = q[2] / r;
    // suelo de p: en f32 cerca del vacio la resta E - rho|u|^2/2 cancela y sale p < 0
    w[0] = r; w[1] = u; w[2] = v; w[3] = fmax(G1 * (q[3] - T(0.5) * r * (u * u + v * v)), T(1e-12));
}

// Estado de frontera por invariantes de Riemann. n: normal unitaria hacia fuera.
__device__ void riemann(const T* w, T nx, T ny, const T* inf, T* o) {
    T c = sqrt(GM * w[3] / w[0]), un = w[1] * nx + w[2] * ny;
    if (un >= c) { for (int k = 0; k < 4; ++k) o[k] = w[k]; return; }
    T ci = sqrt(GM * inf[3] / inf[0]), uni = inf[1] * nx + inf[2] * ny;
    if (uni <= -ci) { for (int k = 0; k < 4; ++k) o[k] = inf[k]; return; }
    T rp = un + T(2) * c / G1, rm = uni - T(2) * ci / G1;
    T unb = T(0.5) * (rp + rm), cb = T(0.25) * G1 * (rp - rm);
    const T* s = unb > T(0) ? w : inf;
    T ent = s[3] / pow(s[0], GM);
    T usn = s[1] * nx + s[2] * ny;
    T rb = pow(cb * cb / (GM * ent), T(1) / G1);
    o[0] = rb; o[1] = s[1] + (unb - usn) * nx; o[2] = s[2] + (unb - usn) * ny;
    o[3] = rb * cb * cb / GM;
}

// Rellena una capa fantasma g a partir de la celda interior s (mismo convenio en los 4 lados).
__device__ void fantasma(T* W, int sp, int g, int s, int esp, int tipo, T nx, T ny,
                         const T* inf, int viscoso) {
    T w[4], o[4];
    for (int k = 0; k < 4; ++k) w[k] = W[k * sp + s];
    if (tipo == 0 && viscoso) {                       // no deslizamiento, adiabatica
        o[0] = w[0]; o[1] = -w[1]; o[2] = -w[2]; o[3] = w[3];
    } else if (tipo == 0 || tipo == 4) {              // deslizante / simetria
        T un = w[1] * nx + w[2] * ny;
        o[0] = w[0]; o[1] = w[1] - T(2) * un * nx; o[2] = w[2] - T(2) * un * ny; o[3] = w[3];
    } else if (tipo == 1 || tipo == 3) {              // corte / periodico: copia de esp
        for (int k = 0; k < 4; ++k) o[k] = W[k * sp + esp];
    } else if (tipo == 2) {
        riemann(w, nx, ny, inf, o);
    } else {
        for (int k = 0; k < 4; ++k) o[k] = w[k];
    }
    for (int k = 0; k < 4; ++k) W[k * sp + g] = o[k];
}

extern "C" __global__ void primitivas(const T* Q, T* W, int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c % nx, nc = ny * nx, P = nx + 4, sp = (ny + 4) * P;
    T q[4], w[4];
    for (int k = 0; k < 4; ++k) q[k] = Q[k * nc + c];
    a_prim(q, w);
    for (int k = 0; k < 4; ++k) W[k * sp + (j + 2) * P + i + 2] = w[k];
}

// Sur y norte: un hilo por columna y lado. Las capas de borde de riemann/extrapola
// salen de la celda pegada a la cara, las de pared/simetria del espejo capa a capa.
extern "C" __global__ void fantasmas_sn(T* W, const T* Sxe, const T* Sye, const int* ts,
                                        const int* tn, const T* inf, int viscoso, int ny, int nx,
                                        const T* rx, const T* ry, T om, const T* dr) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 2 * nx) return;
    int N = 2 * nx;
    // cabeceo: la corriente libre vista desde el perfil que gira, w = U - Omega x r
    T infl[4] = {inf[0], inf[1] + om * ry[t], inf[2] - om * rx[t], inf[3]};
    int lado = t / nx, i = t % nx, P = nx + 4, sp = (ny + 4) * P;
    int jf = lado ? ny : 0;
    T sx = Sxe[jf * nx + i], sy = Sye[jf * nx + i], m = sqrt(sx * sx + sy * sy);
    T nx_ = lado ? sx / m : -sx / m, ny_ = lado ? sy / m : -sy / m;
    int tipo = lado ? tn[i] : ts[i];
    for (int L = 1; L <= 2; ++L) {
        int jg = lado ? ny - 1 + L : -L;
        int jm = (tipo == 0 || tipo == 4 || tipo == 1) ? (lado ? ny - L : L - 1) : (lado ? ny - 1 : 0);
        int im = (tipo == 1) ? nx - 1 - i : i;
        int g = (jg + 2) * P + i + 2, s = (jm + 2) * P + i + 2, e = (jm + 2) * P + im + 2;
        fantasma(W, sp, g, s, e, tipo, nx_, ny_, infl, viscoso);
        if (tipo == 2 && om != T(0)) {          // la capa fantasma, en su sitio del campo lineal
            W[sp + g] += om * dr[(2 * L - 1) * N + t];
            W[2 * sp + g] -= om * dr[(2 * L - 2) * N + t];
        }
    }
}

// Oeste y este, sobre todas las filas rellenas (las fantasma de sur/norte incluidas: esquinas).
extern "C" __global__ void fantasmas_oe(T* W, const T* Sxx, const T* Syx, const int* to,
                                        const int* te, const T* inf, int viscoso, int ny, int nx,
                                        const T* rx, const T* ry, T om, const T* dr) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int R = ny + 4;
    if (t >= 2 * R) return;
    int NR = 2 * R;
    T infl[4] = {inf[0], inf[1] + om * ry[t], inf[2] - om * rx[t], inf[3]};
    int lado = t / R, jp = t % R, P = nx + 4, sp = R * P;
    int jj = min(max(jp - 2, 0), ny - 1), N = nx + 1;
    int f = jj * N + (lado ? nx : 0);
    T sx = Sxx[f], sy = Syx[f], m = sqrt(sx * sx + sy * sy);
    T nx_ = lado ? sx / m : -sx / m, ny_ = lado ? sy / m : -sy / m;
    int tipo = lado ? te[jj] : to[jj];
    for (int L = 1; L <= 2; ++L) {
        int ig = lado ? nx - 1 + L : -L;
        int im;
        if (tipo == 3) im = lado ? L - 1 : nx - L;
        else if (tipo == 0 || tipo == 4) im = lado ? nx - L : L - 1;
        else im = lado ? nx - 1 : 0;
        int g = jp * P + ig + 2, s = jp * P + im + 2;
        fantasma(W, sp, g, s, s, tipo, nx_, ny_, infl, viscoso);
        if (tipo == 2 && om != T(0)) {
            W[sp + g] += om * dr[(2 * L - 1) * NR + t];
            W[2 * sp + g] -= om * dr[(2 * L - 2) * NR + t];
        }
    }
}

// Van Albada con corte en extremos (a b <= 0: TVD). EPS, en unidades de la corriente
// libre, suaviza las regiones casi uniformes, que es donde el corte hace ciclar el residuo.
__device__ __forceinline__ T albada(T a, T b) {
    if (a * b <= T(0)) return T(0);
    const T e = T(EPS);
    return (a * (b * b + e) + b * (a * a + e)) / (a * a + b * b + T(2) * e);
}

// AUSM+-up por cara. dir 0: caras xi (ny, nx+1); dir 1: caras eta (ny+1, nx).
// F (4, caras) ya multiplicado por |S|; lam = (|u_n| + c)|S| / 2 (peso de la diagonal).
extern "C" __global__ void flujos(const T* W, const T* Sx, const T* Sy, T* F, T* lam,
                                  const int* tA, const int* tB, const T* Scx, const T* Scy,
                                  const T* Vf, const T* mut, int dir, int ny, int nx, T mco2,
                                  int orden, T mu_inf, T gm2, T suth, T pr, T prt, T* tau) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    int nf = dir ? (ny + 1) * nx : ny * (nx + 1);
    if (f >= nf) return;
    int P = nx + 4, sp = (ny + 4) * P, j, i, st;
    if (dir) { j = f / nx; i = f % nx; st = P; } else { j = f / (nx + 1); i = f % (nx + 1); st = 1; }
    int r = (j + 2) * P + i + 2;            // primera celda a la derecha / arriba
    T sx = Sx[f], sy = Sy[f], S = sqrt(sx * sx + sy * sy), nx_ = sx / S, ny_ = sy / S;
    // Reconstruccion en (rho, u_n, u_t, p) de la cara: el limitador es por componente y
    // solo asi es invariante a giro y exacto en la reflexion de pared/simetria.
    T e[4][4];
    for (int s = 0; s < 4; ++s) {
        int c = r + (s - 2) * st;
        T u = W[sp + c], v = W[2 * sp + c];
        e[s][0] = W[c]; e[s][1] = u * nx_ + v * ny_; e[s][2] = -u * ny_ + v * nx_; e[s][3] = W[3 * sp + c];
    }
    T wl[4], wr[4];
    for (int k = 0; k < 4; ++k) {
        T ll = e[0][k], l = e[1][k], rr = e[2][k], r2 = e[3][k];
        wl[k] = l; wr[k] = rr;
        if (orden > 1) {
            wl[k] = l + T(0.5) * albada(l - ll, rr - l);
            wr[k] = rr - T(0.5) * albada(rr - l, r2 - rr);
        }
    }
    if (wl[0] <= T(0) || wl[3] <= T(0) || wr[0] <= T(0) || wr[3] <= T(0))
        for (int k = 0; k < 4; ++k) { wl[k] = e[1][k]; wr[k] = e[2][k]; }
    // pared y simetria: flujo de solo presion, con la p reconstruida del lado fluido. El
    // AUSM entre la celda y su reflejo mete un piston (Ku y P5 con la u_n de la celda) que
    // sube la p de pared un 7-9 % en el rombo a M 2 y da Cd +13 %.
    int borde = dir ? (j == 0 ? tA[i] : (j == ny ? tB[i] : -1))
                    : (i == 0 ? tA[j] : (i == nx ? tB[j] : -1));
    T fl[4], lm;
    if (borde == 0 || borde == 4) {
        T pw = (dir ? j == 0 : i == 0) ? wr[3] : wl[3];
        fl[0] = T(0); fl[1] = pw * nx_ * S; fl[2] = pw * ny_ * S; fl[3] = T(0);
        const T* w = (dir ? j == 0 : i == 0) ? wr : wl;
        lm = T(0.5) * (fabs(w[1]) + sqrt(GM * w[3] / w[0])) * S;
    } else {
    T rl = wl[0], ul = wl[1], pl = wl[3];
    T rR = wr[0], uR = wr[1], pR = wr[3];
    T hl = GM / G1 * pl / rl + T(0.5) * (wl[1] * wl[1] + wl[2] * wl[2]);
    T hr = GM / G1 * pR / rR + T(0.5) * (wr[1] * wr[1] + wr[2] * wr[2]);
    T asl = sqrt(T(2) * G1 / (GM + T(1)) * hl), asr = sqrt(T(2) * G1 / (GM + T(1)) * hr);
    T a12 = fmin(asl * asl / fmax(asl, ul), asr * asr / fmax(asr, -uR));
    T ml = ul / a12, mr = uR / a12;
    T mb2 = T(0.5) * (ul * ul + uR * uR) / (a12 * a12);
    T mo2 = fmin(T(1), fmax(mb2, mco2)), mo = sqrt(mo2), fa = mo * (T(2) - mo);
    T r12 = T(0.5) * (rl + rR);
    const T be = T(0.125), kp = T(0.25), ku = T(0.75), al = T(3) / T(16) * (T(-4) + T(5) * fa * fa);
    T m4p, m4m, p5p, p5m;
    if (fabs(ml) >= T(1)) { m4p = T(0.5) * (ml + fabs(ml)); p5p = m4p / ml; }
    else {
        T m2p = T(0.25) * (ml + T(1)) * (ml + T(1)), m2m = -T(0.25) * (ml - T(1)) * (ml - T(1));
        m4p = m2p * (T(1) - T(16) * be * m2m);
        p5p = m2p * ((T(2) - ml) - T(16) * al * ml * m2m);
    }
    if (fabs(mr) >= T(1)) { m4m = T(0.5) * (mr - fabs(mr)); p5m = m4m / mr; }
    else {
        T m2p = T(0.25) * (mr + T(1)) * (mr + T(1)), m2m = -T(0.25) * (mr - T(1)) * (mr - T(1));
        m4m = m2m * (T(1) + T(16) * be * m2p);
        p5m = m2m * ((-T(2) - mr) + T(16) * al * mr * m2p);
    }
    T m12 = m4p + m4m - kp / fa * fmax(T(1) - mb2, T(0)) * (pR - pl) / (r12 * a12 * a12);
    T p12 = p5p * pl + p5m * pR - ku * p5p * p5m * (rl + rR) * fa * a12 * (uR - ul);
    T md = a12 * m12 * (m12 > T(0) ? rl : rR);
    const T* wu = m12 > T(0) ? wl : wr;
    T hu = m12 > T(0) ? hl : hr;
    T uu = wu[1] * nx_ - wu[2] * ny_, vu = wu[1] * ny_ + wu[2] * nx_;
    fl[0] = md * S;
    fl[1] = (md * uu + p12 * nx_) * S;
    fl[2] = (md * vu + p12 * ny_) * S;
    fl[3] = md * hu * S;
    // radio espectral: el maximo de las dos celdas, para que A_N/2 - lam I sea disipativo
    // tambien con la vecina (con la media, la cara de remanso del rombo a M 2 diverge)
    T ra = T(0);
    for (int s = 0; s < 2; ++s) {
        int c = r - (1 - s) * st;
        T u_ = W[sp + c] * nx_ + W[2 * sp + c] * ny_;
        ra = fmax(ra, fabs(u_) + sqrt(GM * W[3 * sp + c] / W[c]));
    }
    lm = T(0.5) * ra * S;
    }
    if (mu_inf > T(0)) {
        // Navier-Stokes: gradientes de u, v, T en la cara con la metrica completa,
        // grad f = (f_n S + f_c S_c) / V; f_n a traves de la cara, f_c por las cuatro
        // celdas de alrededor. Pared no deslizante: la fantasma es -u y T igual (adiabatica).
        int ot = dir ? 1 : P, L = r - st, R = r;
        T sxc = Scx[f], syc = Scy[f], iv = T(1) / Vf[f];
        T g[3][2], val[3], tL, tR;
        for (int q = 0; q < 3; ++q) {
            int k0 = q < 2 ? (q + 1) * sp : -1;
            #define CAMPO(c) (q < 2 ? W[k0 + (c)] : gm2 * W[3 * sp + (c)] / W[c])
            T fL = CAMPO(L), fR = CAMPO(R);
            T fc = T(0.25) * (CAMPO(L + ot) + CAMPO(R + ot) - CAMPO(L - ot) - CAMPO(R - ot));
            #undef CAMPO
            T fn = fR - fL;
            g[q][0] = (fn * sx + fc * sxc) * iv;
            g[q][1] = (fn * sy + fc * syc) * iv;
            val[q] = T(0.5) * (fL + fR);
            if (q == 2) { tL = fL; tR = fR; }
        }
        T tf = T(0.5) * (tL + tR);
        T mu = mu_inf * tf * sqrt(tf) * (T(1) + suth) / (tf + suth);     // Sutherland, T_inf = 1
        T mt = T(0.5) * (mut[L] + mut[R]);
        T me = mu + mt;
        T cpg = GM / (G1 * gm2);                  // c_p con p = rho T / (gamma M^2)
        T kc = cpg * (mu / pr + mt / prt);
        T dv = g[0][0] + g[1][1];
        T txx = me * (T(2) * g[0][0] - T(2) / T(3) * dv);
        T tyy = me * (T(2) * g[1][1] - T(2) / T(3) * dv);
        T txy = me * (g[0][1] + g[1][0]);
        T fx = txx * sx + txy * sy, fy = txy * sx + tyy * sy;
        fl[1] -= fx; fl[2] -= fy;
        fl[3] -= val[0] * fx + val[1] * fy + kc * (g[2][0] * sx + g[2][1] * sy);
        if (dir && j == 0) { tau[i] = fx; tau[nx + i] = fy; }
        T rf = T(0.5) * (W[L] + W[R]);
        lm += me / rf * fmax(T(4) / T(3), GM / pr) * S * S * iv;
    }
    for (int q = 0; q < 4; ++q) F[q * nf + f] = fl[q];
    lam[f] = lm;
}



// Residuo por celda y diagonal escalar del implicito: D = sum(lam) (1 + 1/cfl) + 3J/(2 dt_fis).
extern "C" __global__ void residuo(const T* Fx, const T* Fe, const T* lx, const T* le,
                                   const T* J, T* R, T* D, T cfl, T idt, int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c % nx, N = nx + 1, nc = ny * nx;
    int fw = j * N + i, fs = j * nx + i, fn = fs + nx;
    int nfx = ny * N, nfe = (ny + 1) * nx;
    for (int k = 0; k < 4; ++k)
        R[k * nc + c] = Fx[k * nfx + fw + 1] - Fx[k * nfx + fw] + Fe[k * nfe + fn] - Fe[k * nfe + fs];
    T s = lx[fw] + lx[fw + 1] + le[fs] + le[fn];
    D[c] = s * (T(1) + T(1) / cfl) + T(1.5) * J[c] * idt;
}

// y += A(w, S) x, Jacobiano de F.S en conservativas.
__device__ __forceinline__ void jac(const T* w, T sx, T sy, T A[4][4]) {
    T u = w[1], v = w[2], vn = u * sx + v * sy, q2 = u * u + v * v;
    T ph = T(0.5) * G1 * q2, H = GM / G1 * w[3] / w[0] + T(0.5) * q2;
    A[0][0] = 0; A[0][1] = sx; A[0][2] = sy; A[0][3] = 0;
    A[1][0] = ph * sx - u * vn; A[1][1] = vn - (GM - T(2)) * u * sx; A[1][2] = u * sy - G1 * v * sx; A[1][3] = G1 * sx;
    A[2][0] = ph * sy - v * vn; A[2][1] = v * sx - G1 * u * sy; A[2][2] = vn - (GM - T(2)) * v * sy; A[2][3] = G1 * sy;
    A[3][0] = vn * (ph - H); A[3][1] = H * sx - G1 * u * vn; A[3][2] = H * sy - G1 * v * vn; A[3][3] = GM * vn;
}

// B = A(w_N, S)/2 - lam I: acoplamiento de la celda con su vecina N (S hacia N).
__device__ __forceinline__ void bloque(const T* W, int sp, int pN, T sx, T sy, T lm, T B[4][4]) {
    T w[4];
    for (int k = 0; k < 4; ++k) w[k] = W[k * sp + pN];
    jac(w, sx, sy, B);
    for (int a = 0; a < 4; ++a) { for (int b = 0; b < 4; ++b) B[a][b] *= T(0.5); B[a][a] -= lm; }
}

// M += B_g Rf: la fantasma g de una frontera pared/simetria/extrapola es funcion de la
// celda P (reflexion Rf), asi que su acoplamiento va a la diagonal. Lejano: se omite.
__device__ void frontera(const T* W, int sp, int g, int tipo, int viscoso, T sx, T sy, T lm,
                         T M[4][4]) {
    if (!(tipo == 0 || tipo == 4 || tipo == 5)) return;
    T B[4][4], Rf[4][4];
    bloque(W, sp, g, sx, sy, lm, B);
    for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) Rf[a][b] = T(a == b);
    if (tipo == 0 && viscoso) { Rf[1][1] = T(-1); Rf[2][2] = T(-1); }
    else if (tipo != 5) {
        T m = sqrt(sx * sx + sy * sy), nx = sx / m, ny = sy / m;
        Rf[1][1] = T(1) - T(2) * nx * nx; Rf[1][2] = -T(2) * nx * ny;
        Rf[2][1] = -T(2) * nx * ny; Rf[2][2] = T(1) - T(2) * ny * ny;
    }
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) {
            T s = T(0);
            for (int m = 0; m < 4; ++m) s += B[a][m] * Rf[m][b];
            M[a][b] += s;
        }
}

// Celda k de una linea: columna a de arriba abajo y luego columna b de abajo arriba.
__device__ __forceinline__ void celda(int k, int a, int b, int ny, int* j, int* i) {
    if (a >= 0 && k < ny) { *j = ny - 1 - k; *i = a; }
    else { *j = k - (a >= 0 ? ny : 0); *i = b; }
}

// Posicion de la linea l en el almacen de la factorizacion: las de un color, contiguas. La
// factorizacion (La, Mi, Cp: 16 por celda) y Rp/rhs (4) van por (k, linea) con las 16 (o 4)
// entradas de la celda seguidas: un warp de `sustituir` (8 lineas x 4 componentes) lee
// tramos contiguos, y cada hilo su fila de 4 de un golpe.
__device__ __forceinline__ int lin(int l, int nlin) { return (l & 1) * ((nlin + 1) >> 1) + (l >> 1); }

// Vecina en la linea: d = -1 anterior, +1 siguiente. Devuelve 0 si es frontera.
__device__ int vecina_linea(int k, int n, int d, int a, int b, int ny, int nx,
                            const T* Sxe, const T* Sye, const T* le, int* c, T* sx, T* sy, T* lm) {
    int kk = k + d;
    if (kk < 0 || kk >= n) return 0;
    int j, i, jn, in_;
    celda(k, a, b, ny, &j, &i);
    celda(kk, a, b, ny, &jn, &in_);
    int f; T sg;
    if (in_ == i) { if (jn > j) { f = (j + 1) * nx + i; sg = T(1); } else { f = j * nx + i; sg = T(-1); } }
    else { f = i; sg = T(-1); }                        // cruce del corte: cara sur propia
    *sx = sg * Sxe[f]; *sy = sg * Sye[f]; *lm = le[f];
    *c = jn * nx + in_;
    return 1;
}

// Factorizacion de las lineas eta (una vez por iteracion: no depende de dQ). Por celda:
// La = bloque con la anterior, Mi = (D + fronteras - La C'_{k-1})^{-1}, Cp = Mi U.
// En dos kernels: los bloques no dependen de la recursion y van un hilo por celda
// (`bloques_linea`: D + fronteras a Mi, L a La, U a Cp); la recursion (`factorizar`) va con
// cuatro hilos por linea, uno por fila, como `sustituir`. Misma aritmetica, mismo orden.
extern "C" __global__ void bloques_linea(const T* W, const T* Sxx, const T* Syx, const T* Sxe,
                                         const T* Sye, const T* lx, const T* le, const T* D,
                                         T* La, T* Mi, T* Cp, const int* la, const int* lb,
                                         const int* ts, const int* tn, const int* to, const int* te,
                                         int viscoso, int nlin, int nk, int periodico, int ny, int nx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nk * nlin) return;
    int l = t % nlin, k = t / nlin;
    int a = la[l], b = lb[l], n = (a >= 0 ? 2 : 1) * ny;
    if (k >= n) return;
    int P = nx + 4, sp = (ny + 4) * P, N = nx + 1;
    T L[4][4], M[4][4], U[4][4];
    int j, i; celda(k, a, b, ny, &j, &i);
    int c = j * nx + i;
    for (int p = 0; p < 4; ++p) { for (int q = 0; q < 4; ++q) M[p][q] = T(0); M[p][p] = D[c]; }
    if (j == 0) { int f = i; frontera(W, sp, 1 * P + i + 2, ts[i], viscoso, -Sxe[f], -Sye[f], le[f], M); }
    if (j == ny - 1) { int f = ny * nx + i; frontera(W, sp, (ny + 2) * P + i + 2, tn[i], viscoso, Sxe[f], Sye[f], le[f], M); }
    if (!periodico && i == 0) { int f = j * N; frontera(W, sp, (j + 2) * P + 1, to[j], viscoso, -Sxx[f], -Syx[f], lx[f], M); }
    if (!periodico && i == nx - 1) { int f = j * N + nx; frontera(W, sp, (j + 2) * P + nx + 2, te[j], viscoso, Sxx[f], Syx[f], lx[f], M); }
    int cv; T sx, sy, lm;
    if (vecina_linea(k, n, -1, a, b, ny, nx, Sxe, Sye, le, &cv, &sx, &sy, &lm))
        bloque(W, sp, (cv / nx + 2) * P + cv % nx + 2, sx, sy, lm, L);
    else for (int p = 0; p < 4; ++p) for (int q = 0; q < 4; ++q) L[p][q] = T(0);
    if (vecina_linea(k, n, 1, a, b, ny, nx, Sxe, Sye, le, &cv, &sx, &sy, &lm))
        bloque(W, sp, (cv / nx + 2) * P + cv % nx + 2, sx, sy, lm, U);
    else for (int p = 0; p < 4; ++p) for (int q = 0; q < 4; ++q) U[p][q] = T(0);
    int o = (k * nlin + lin(l, nlin)) * 16;
    for (int p = 0; p < 4; ++p)
        for (int q = 0; q < 4; ++q) { Mi[o + p * 4 + q] = M[p][q]; La[o + p * 4 + q] = L[p][q]; Cp[o + p * 4 + q] = U[p][q]; }
}

extern "C" __global__ void factorizar(const T* __restrict__ La, T* Mi, T* Cp, const int* la,
                                      int nlin, int ny) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int l = t >> 2, p = t & 3;
    if (l >= nlin) return;
    unsigned mask = 0xFu << (threadIdx.x & 28);
    int n = (la[l] >= 0 ? 2 : 1) * ny, lp = lin(l, nlin);
    T cpp[4] = {T(0), T(0), T(0), T(0)};       // fila p de C' de la celda anterior
    for (int k = 0; k < n; ++k) {
        int o = (k * nlin + lp) * 16 + p * 4;
        T4 x4 = *reinterpret_cast<const T4*>(Mi + o);
        T M[4] = {x4.x, x4.y, x4.z, x4.w};
        x4 = *reinterpret_cast<const T4*>(Cp + o);
        T U[4] = {x4.x, x4.y, x4.z, x4.w};
        if (k > 0) {
            x4 = *reinterpret_cast<const T4*>(La + o);
            T L[4] = {x4.x, x4.y, x4.z, x4.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                T s = T(0);
                #pragma unroll
                for (int m = 0; m < 4; ++m) s += L[m] * __shfl_sync(mask, cpp[q], m, 4);
                M[q] -= s;
            }
        }
        // inversa por Gauss-Jordan sin pivotar (M diagonal dominante), una fila por hilo
        T X[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) X[q] = T(p == q);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (p == r) {
                T piv = T(1) / M[r];
                #pragma unroll
                for (int q = 0; q < 4; ++q) { M[q] *= piv; X[q] *= piv; }
            }
            T Mr[4], Xr[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) { Mr[q] = __shfl_sync(mask, M[q], r, 4); Xr[q] = __shfl_sync(mask, X[q], r, 4); }
            if (p != r) {
                T f = M[r];
                #pragma unroll
                for (int q = 0; q < 4; ++q) { M[q] -= f * Mr[q]; X[q] -= f * Xr[q]; }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            T s = T(0);
            #pragma unroll
            for (int m = 0; m < 4; ++m) s += X[m] * __shfl_sync(mask, U[q], m, 4);
            cpp[q] = s;
        }
        *reinterpret_cast<T4*>(Cp + o) = make_T4(cpp[0], cpp[1], cpp[2], cpp[3]);
        *reinterpret_cast<T4*>(Mi + o) = make_T4(X[0], X[1], X[2], X[3]);
    }
}

// rhs = -R - sum_xi B dQ_N, por celda (paralelo). Solo las celdas de lineas de color `color`.
extern "C" __global__ void rhs_xi(const T* W, const T* Sxx, const T* Syx, const T* lx,
                                  const T* R, const T* dQ, T* rhs, const int* color_de,
                                  const int* kc, const int* lc, int nlin,
                                  int color, int periodico, int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c % nx, nc = ny * nx, P = nx + 4, sp = (ny + 4) * P, N = nx + 1;
    if (color >= 0 && color_de[i] != color) return;
    T r[4];
    for (int q = 0; q < 4; ++q) r[q] = -R[q * nc + c];
    for (int s = 0; s < 2; ++s) {
        int ii = s ? i + 1 : i - 1, f = j * N + (s ? i + 1 : i);
        if (ii < 0 || ii >= nx) { if (!periodico) continue; ii = (ii + nx) % nx; }
        T sg = s ? T(1) : T(-1), B[4][4];
        bloque(W, sp, (j + 2) * P + ii + 2, sg * Sxx[f], sg * Syx[f], lx[f], B);
        int cn = j * nx + ii;
        T d[4];
        for (int q = 0; q < 4; ++q) d[q] = dQ[q * nc + cn];
        for (int p = 0; p < 4; ++p)
            for (int q = 0; q < 4; ++q) r[p] -= B[p][q] * d[q];
    }
    int o = (kc[c] * nlin + lc[c]) * 4;
    for (int q = 0; q < 4; ++q) rhs[o + q] = r[q];
}

// Sustitucion por lineas con la factorizacion guardada. Cuatro hilos por linea, uno por
// componente: los productos 4x4 van por __shfl_sync dentro del grupo y la cadena
// secuencial de la recursion baja de 32 FMA dependientes por celda a 4. color -1: todas.
// Hay pocas lineas (~250 por color: menos de un warp por SM), asi que lo que manda es la
// latencia de memoria de cada celda. Las cargas no dependen de la recursion: se piden las de
// PF celdas de golpe y luego se encadena. Misma aritmetica y mismo orden que celda a celda.
#define PF 8
extern "C" __global__ void sustituir(const T* __restrict__ La, const T* __restrict__ Mi,
                                     const T* __restrict__ Cp, const T* __restrict__ rhs,
                                     T* __restrict__ dQ, T* __restrict__ Rp,
                                     const int* la, const int* lb, int nlin,
                                     int color, int ny, int nx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int g = t >> 2, p = t & 3;
    int l = color < 0 ? g : 2 * g + color;
    if (l >= nlin) return;                       // los 4 hilos del grupo salen juntos
    unsigned mask = 0xFu << (threadIdx.x & 28);
    int a = la[l], b = lb[l], n = (a >= 0 ? 2 : 1) * ny, nc = ny * nx, lp = lin(l, nlin);
    // doble bufer: las cargas del bloque siguiente salen mientras se encadena el actual
#define CARGA_F(B, K0) _Pragma("unroll") for (int d = 0; d < PF; ++d) { if ((K0) + d < n) { \
        int o = ((K0) + d) * nlin + lp; B##o[d] = o; B##r[d] = rhs[o * 4 + p]; \
        T4 x4 = *reinterpret_cast<const T4*>(La + o * 16 + p * 4); \
        B##l[d][0] = x4.x; B##l[d][1] = x4.y; B##l[d][2] = x4.z; B##l[d][3] = x4.w; \
        x4 = *reinterpret_cast<const T4*>(Mi + o * 16 + p * 4); \
        B##m[d][0] = x4.x; B##m[d][1] = x4.y; B##m[d][2] = x4.z; B##m[d][3] = x4.w; } }
#define PASO_F(B, K0) _Pragma("unroll") for (int d = 0; d < PF; ++d) { if ((K0) + d < n) { \
        T s = B##r[d]; \
        _Pragma("unroll") for (int q = 0; q < 4; ++q) s -= B##l[d][q] * __shfl_sync(mask, rp, q, 4); \
        T acc = T(0); \
        _Pragma("unroll") for (int q = 0; q < 4; ++q) acc += B##m[d][q] * __shfl_sync(mask, s, q, 4); \
        rp = acc; Rp[B##o[d] * 4 + p] = rp; } }
    T rp = T(0);
    {
        T Al[PF][4], Am[PF][4], Ar[PF], Bl[PF][4], Bm[PF][4], Br[PF];
        int Ao[PF], Bo[PF];
        CARGA_F(A, 0)
        for (int k0 = 0; k0 < n; k0 += 2 * PF) {
            CARGA_F(B, k0 + PF)
            PASO_F(A, k0)
            CARGA_F(A, k0 + 2 * PF)
            PASO_F(B, k0 + PF)
        }
    }
#define CARGA_B(B, K1) _Pragma("unroll") for (int d = 0; d < PF; ++d) { int k = (K1) - d; if (k >= 0) { \
        int j, i; celda(k, a, b, ny, &j, &i); int o = k * nlin + lp; B##o[d] = j * nx + i; \
        B##r[d] = Rp[o * 4 + p]; \
        T4 x4 = *reinterpret_cast<const T4*>(Cp + o * 16 + p * 4); \
        B##c[d][0] = x4.x; B##c[d][1] = x4.y; B##c[d][2] = x4.z; B##c[d][3] = x4.w; } }
#define PASO_B(B, K1) _Pragma("unroll") for (int d = 0; d < PF; ++d) { int k = (K1) - d; if (k >= 0) { \
        T s = B##r[d]; \
        if (k < n - 1) { _Pragma("unroll") for (int q = 0; q < 4; ++q) s -= B##c[d][q] * __shfl_sync(mask, x, q, 4); } \
        x = s; dQ[p * nc + B##o[d]] = x; } }
    T x = T(0);
    {
        T Ac[PF][4], Ar[PF], Bc[PF][4], Br[PF];
        int Ao[PF], Bo[PF];
        CARGA_B(A, n - 1)
        for (int k1 = n - 1; k1 >= 0; k1 -= 2 * PF) {
            CARGA_B(B, k1 - PF)
            PASO_B(A, k1)
            CARGA_B(A, k1 - 2 * PF)
            PASO_B(B, k1 - PF)
        }
    }
}

// Q += w dQ. w acota el cambio relativo de rho y p (linealizado) a CAMBIO_MAX -- el
// implicito a CFL alto no sabe de vacio: el arranque de un cuerpo romo a M 3 lo pide --
// y luego se parte por 2 hasta que rho y p salgan positivas.
extern "C" __global__ void actualizar(T* Q, const T* dQ, int nc) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nc) return;
    T q[4], d[4];
    for (int k = 0; k < 4; ++k) { q[k] = Q[k * nc + c]; d[k] = dQ[k * nc + c]; }
    T u = q[1] / q[0], v = q[2] / q[0];
    T p = G1 * (q[3] - T(0.5) * q[0] * (u * u + v * v));
    T dp = G1 * (d[3] - u * d[1] - v * d[2] + T(0.5) * (u * u + v * v) * d[0]);
    const T f = T(0.3);
    T w = fmin(T(1), fmin(f * q[0] / (fabs(d[0]) + T(1e-30)), f * p / (fabs(dp) + T(1e-30))));
    for (int m = 0; m < 10; ++m) {
        T r = q[0] + w * d[0], uu = (q[1] + w * d[1]) / r, vv = (q[2] + w * d[2]) / r;
        T pn = G1 * (q[3] + w * d[3] - T(0.5) * r * (uu * uu + vv * vv));   // como en a_prim
        if (r > T(0.2) * q[0] && pn > T(0.2) * p) break;
        w *= T(0.5);
    }
    for (int k = 0; k < 4; ++k) Q[k * nc + c] = q[k] + w * d[k];
}

// ------------------------------------------------------------------ Spalart-Allmaras
// Escalar con fantasmas (nu_tilde o mu_t): pared -> -a (valor de pared 0), corte -> espejo,
// lejano -> a_inf si entra (u.n < 0) o la celda si sale, resto -> copia del espejo.
__device__ void fantasma_esc(T* A, const T* W, int sp, int g, int s, int esp, int tipo,
                             T nx, T ny, T a_inf) {
    T v;
    if (tipo == 0) v = -A[s];
    else if (tipo == 1 || tipo == 3) v = A[esp];
    else if (tipo == 2) v = (W[sp + s] * nx + W[2 * sp + s] * ny < T(0)) ? a_inf : A[s];
    else v = A[s];
    A[g] = v;
}

extern "C" __global__ void esc_sn(T* A, const T* W, const T* Sxe, const T* Sye, const int* ts,
                                  const int* tn, T a_inf, int ny, int nx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= 2 * nx) return;
    int lado = t / nx, i = t % nx, P = nx + 4, sp = (ny + 4) * P;
    int jf = lado ? ny : 0;
    T sx = Sxe[jf * nx + i], sy = Sye[jf * nx + i], m = sqrt(sx * sx + sy * sy);
    T nx_ = lado ? sx / m : -sx / m, ny_ = lado ? sy / m : -sy / m;
    int tipo = lado ? tn[i] : ts[i];
    for (int L = 1; L <= 2; ++L) {
        int jg = lado ? ny - 1 + L : -L;
        int jm = (tipo == 2 || tipo == 5) ? (lado ? ny - 1 : 0) : (lado ? ny - L : L - 1);
        int im = (tipo == 1) ? nx - 1 - i : i;
        fantasma_esc(A, W, sp, (jg + 2) * P + i + 2, (jm + 2) * P + i + 2, (jm + 2) * P + im + 2,
                     tipo, nx_, ny_, a_inf);
    }
}

extern "C" __global__ void esc_oe(T* A, const T* W, const T* Sxx, const T* Syx, const int* to,
                                  const int* te, T a_inf, int ny, int nx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int R = ny + 4;
    if (t >= 2 * R) return;
    int lado = t / R, jp = t % R, P = nx + 4, sp = R * P;
    int jj = min(max(jp - 2, 0), ny - 1), N = nx + 1;
    int f = jj * N + (lado ? nx : 0);
    T sx = Sxx[f], sy = Syx[f], m = sqrt(sx * sx + sy * sy);
    T nx_ = lado ? sx / m : -sx / m, ny_ = lado ? sy / m : -sy / m;
    int tipo = lado ? te[jj] : to[jj];
    for (int L = 1; L <= 2; ++L) {
        int ig = lado ? nx - 1 + L : -L, im;
        if (tipo == 3) im = lado ? L - 1 : nx - L;
        else if (tipo == 2 || tipo == 5) im = lado ? nx - 1 : 0;
        else im = lado ? nx - L : L - 1;
        fantasma_esc(A, W, sp, jp * P + ig + 2, jp * P + im + 2, jp * P + im + 2, tipo, nx_, ny_, a_inf);
    }
}

__device__ __forceinline__ T mu_lam(const T* W, int sp, int c, T mu_inf, T gm2, T suth) {
    T tt = gm2 * W[3 * sp + c] / W[c];
    return mu_inf * tt * sqrt(tt) * (T(1) + suth) / (tt + suth);
}

// mu_t = rho nu_tilde f_v1 en las celdas interiores.
extern "C" __global__ void sa_mut(const T* W, const T* NT, T* MUT, T mu_inf, T gm2, T suth,
                                  int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int P = nx + 4, sp = (ny + 4) * P, pc = (c / nx + 2) * P + c % nx + 2;
    T rho = W[pc], nt = fmax(NT[pc], T(0));
    T chi = rho * nt / mu_lam(W, sp, pc, mu_inf, gm2, suth), c3 = chi * chi * chi;
    MUT[pc] = rho * nt * c3 / (c3 + T(SA_CV1 * SA_CV1 * SA_CV1));
}

// Residuo de SA (forma no conservativa con los flujos masicos del medio, upwind de 1.er
// orden, difusion ortogonal con c_b2 a la CFL3D) y coeficientes del implicito escalar.
// CO = (diag, aW, aE, aS, aN). dtl: rho J / dt local = rho sum(lam) / cfl.
extern "C" __global__ void sa_residuo(const T* W, const T* NT, const T* Fx, const T* Fe,
                                      const T* Sxx, const T* Syx, const T* Sxe, const T* Sye,
                                      const T* Vx, const T* Ve, const T* J, const T* d,
                                      const T* lx, const T* le, const int* ts, const int* tn,
                                      const int* to, const int* te, T* RN, T* CO, T cfl,
                                      T mu_inf, T gm2, T suth, int periodico, int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int j = c / nx, i = c % nx, nc = ny * nx, P = nx + 4, sp = (ny + 4) * P, N = nx + 1;
    int pc = (j + 2) * P + i + 2;
    // caras: W, E, S, N con su vector hacia fuera, su flujo masico saliente y su g = |S|^2/V
    int fw = j * N + i, fe = fw + 1, fs = j * nx + i, fn = fs + nx;
    int pn[4] = {pc - 1, pc + 1, pc - P, pc + P};
    T sx[4] = {-Sxx[fw], Sxx[fe], -Sxe[fs], Sxe[fn]}, sy[4] = {-Syx[fw], Syx[fe], -Sye[fs], Sye[fn]};
    T mo[4] = {-Fx[fw], Fx[fe], -Fe[fs], Fe[fn]};
    T vf[4] = {Vx[fw], Vx[fe], Ve[fs], Ve[fn]};
    int tb[4] = {i == 0 && !periodico ? to[j] : -1, i == nx - 1 && !periodico ? te[j] : -1,
                 j == 0 ? ts[i] : -1, j == ny - 1 ? tn[i] : -1};
    T rho = W[pc], nt = NT[pc], mu = mu_lam(W, sp, pc, mu_inf, gm2, suth);
    T eP = mu + rho * nt;
    T res = T(0), dg = T(0), a[4];
    T dux = 0, duy = 0, dvx = 0, dvy = 0;
    for (int q = 0; q < 4; ++q) {
        int n_ = pn[q];
        // vorticidad por Green-Gauss con la media de cara
        T uf = T(0.5) * (W[sp + pc] + W[sp + n_]), vf_ = T(0.5) * (W[2 * sp + pc] + W[2 * sp + n_]);
        dux += uf * sx[q]; duy += uf * sy[q]; dvx += vf_ * sx[q]; dvy += vf_ * sy[q];
        T eN = (tb[q] == 0) ? mu_lam(W, sp, n_, mu_inf, gm2, suth) - rho * nt
                            : mu_lam(W, sp, n_, mu_inf, gm2, suth) + W[n_] * NT[n_];
        T ef = T(0.5) * (eP + eN);
        T g = (sx[q] * sx[q] + sy[q] * sy[q]) / vf[q];
        T ad = g / T(SA_SIGMA) * ((T(1) + T(SA_CB2)) * ef - T(SA_CB2) * eP);
        T ac = fmax(-mo[q], T(0));
        res -= (ac + ad) * (NT[n_] - nt);
        a[q] = ac + fmax(ad, T(0));
        dg += a[q];
        if (tb[q] == 0) dg += a[q];                    // pared: la fantasma es -nt
    }
    T Jc = J[c], om = fabs(dvx - duy) / Jc;
    // fuentes (SA-noft2), las mismas formulas que turbulencia.terminos
    T nu = mu / rho, chi = fmax(nt, T(0)) / nu, c3 = chi * chi * chi;
    T fv1 = c3 / (c3 + T(SA_CV1 * SA_CV1 * SA_CV1)), fv2 = T(1) - chi / (T(1) + chi * fv1);
    T dd = fmax(d[c], T(1e-12)), id2 = T(1) / (dd * dd), k2 = T(SA_KAPPA * SA_KAPPA);
    T st = fmax(om + fmax(nt, T(0)) * fv2 * id2 / k2, T(0.3) * om);
    st = fmax(st, T(1e-12));
    T rr = fmin(fmax(nt, T(0)) * id2 / (st * k2), T(10));
    T gg = rr + T(SA_CW2) * (rr * rr * rr * rr * rr * rr - rr);
    T c6 = T(SA_CW3 * SA_CW3 * SA_CW3 * SA_CW3 * SA_CW3 * SA_CW3);
    T fwv = gg * pow((T(1) + c6) / (gg * gg * gg * gg * gg * gg + c6), T(1) / T(6));
    T prod = T(SA_CB1) * st * nt, dest = T(SA_CW1) * fwv * nt * nt * id2;
    res -= rho * Jc * (prod - dest);
    T sl = lx[fw] + lx[fe] + le[fs] + le[fn];
    dg += rho * sl / cfl + rho * Jc * T(2) * T(SA_CW1) * fwv * fmax(nt, T(0)) * id2;
    RN[c] = res;
    CO[c] = dg;
    for (int q = 0; q < 4; ++q) CO[(q + 1) * nc + c] = (tb[q] >= 0 && tb[q] != 1) ? T(0) : a[q];
}

// Implicito escalar de SA: Thomas por lineas eta + rojo-negro en xi, en un kernel.
extern "C" __global__ void sa_lineas(const T* CO, const T* RN, T* dN, T* cp_, T* dp_,
                                     const int* la, const int* lb, int nlin, int color,
                                     int periodico, int ny, int nx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int l = 2 * t + color;
    if (l >= nlin) return;
    int a = la[l], b = lb[l], n = (a >= 0 ? 2 : 1) * ny, nc = ny * nx;
    T cprev = T(0), dprev = T(0);
    for (int k = 0; k < n; ++k) {
        int j, i; celda(k, a, b, ny, &j, &i);
        int c = j * nx + i;
        T r = -RN[c];
        int iw = i - 1, ie = i + 1;
        if (periodico) { iw = (iw + nx) % nx; ie = ie % nx; }
        if (iw >= 0) r += CO[nc + c] * dN[j * nx + iw];
        if (ie < nx) r += CO[2 * nc + c] * dN[j * nx + ie];
        // en la columna a (bajando) la anterior es la de arriba (N) y la siguiente la de abajo (S)
        bool baja = (a >= 0 && k < ny);
        T sub = -(baja ? CO[4 * nc + c] : CO[3 * nc + c]);
        T sup = -(baja ? CO[3 * nc + c] : CO[4 * nc + c]);
        if (k == 0) sub = T(0);
        if (k == n - 1) sup = T(0);
        T den = CO[c] - sub * cprev;
        cprev = sup / den;
        dprev = (r - sub * dprev) / den;
        cp_[c] = cprev; dp_[c] = dprev;
    }
    T x = T(0);
    for (int k = n - 1; k >= 0; --k) {
        int j, i; celda(k, a, b, ny, &j, &i);
        int c = j * nx + i;
        x = dp_[c] - cp_[c] * x;
        dN[c] = x;
    }
}

extern "C" __global__ void sa_actualizar(T* NT, const T* dN, int ny, int nx) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    int pc = (c / nx + 2) * (nx + 4) + c % nx + 2;
    NT[pc] = fmax(NT[pc] + dN[c], T(0));
}
"""

_MOD = {}


def _kernels(dtype):
    clave = np.dtype(dtype).name
    if clave not in _MOD:
        src = _CUDA.replace("{T}", "double" if clave == "float64" else "float").replace(
            "{EPS}", repr(EPS_LIMITADOR))
        src = "".join("#define SA_%s %r\n" % (n.upper(), v) for n, v in tu.CONSTANTES.items()) + src
        m = cp.RawModule(code=src, options=("--use_fast_math",) if clave == "float32" else ())
        _MOD[clave] = {n: m.get_function(n) for n in
                       ("primitivas", "fantasmas_sn", "fantasmas_oe", "flujos", "residuo",
                        "bloques_linea", "factorizar", "rhs_xi", "sustituir", "actualizar", "esc_sn", "esc_oe",
                        "sa_mut", "sa_residuo", "sa_lineas", "sa_actualizar")}
    return _MOD[clave]


def precision_de_malla(X, Y):
    """`(dtype del solver, dtype de la metrica)` que pide la malla.

    Solver en f64 solo si la arista mas corta baja de `DN_MIN_FLOAT32` (f32 da NaN ahi).
    Metrica en f64 solo si el redondeo f32 de las coordenadas (eps32 * |x|max) pasa del
    1e-4 de la arista mas corta; si no, se construye ya en f32.
    """
    ex = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0))
    ey = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))
    h = min(ex[ex > 0].min(), ey[ey > 0].min())
    sol = np.float64 if h < DN_MIN_FLOAT32 else np.float32
    lmax = float(max(np.abs(X).max(), np.abs(Y).max()))
    geo = np.float64 if np.finfo(np.float32).eps * lmax > 1e-4 * h else np.float32
    return np.dtype(sol), np.dtype(np.float64 if sol == np.float64 else geo)


def _fuente_acel(Q, J, ax, ay, R):
    """R -= J S, S = (0, rho a, rho (u.a)): fuerza ficticia del sistema que acelera."""
    _FUENTE(Q[0], Q[1], Q[2], J, ax, ay, R[1], R[2], R[3])


if cp is not None:
    _FUENTE = cp.ElementwiseKernel(
        "T r, T mu, T mv, T J, T ax, T ay", "T R1, T R2, T R3",
        "R1 -= J * r * ax; R2 -= J * r * ay; R3 -= J * (mu * ax + mv * ay);", "fuente_acel")


if cp is not None:
    _FUENTE_GIRO = cp.ElementwiseKernel(
        "T r, T mu, T mv, T J, T rx, T ry, T om", "T R1, T R2, T R3",
        """T fx = om * om * rx, fy = om * om * ry;
        R1 -= J * (T(2) * om * mv + r * fx);
        R2 -= J * (-T(2) * om * mu + r * fy);
        R3 -= J * (mu * fx + mv * fy);""", "fuente_giro")
    _CAMBIO_MARCO = cp.ElementwiseKernel(
        "T r, T rx, T ry, T d", "T mu, T mv, T E",
        """T k0 = (mu * mu + mv * mv) / (T(2) * r);
        mu += r * d * ry; mv -= r * d * rx;
        E += (mu * mu + mv * mv) / (T(2) * r) - k0;""", "cambio_marco")


def _fuente_giro(Q, J, rx, ry, om, R):
    """R -= J S del sistema que gira a Omega_z = om: Coriolis y centrifuga en el momento, el
    trabajo de la centrifuga en la energia (Coriolis no trabaja)."""
    _FUENTE_GIRO(Q[0], Q[1], Q[2], J, rx, ry, om, R[1], R[2], R[3])


def _cambio_marco(Q, rx, ry, d):
    """El mismo estado visto desde ejes cuyo giro cambia en d: w -= d z x r, rho y p fijos."""
    _CAMBIO_MARCO(Q[0], rx, ry, d, Q[1], Q[2], Q[3])


def _rejilla(n, b=128):
    return ((n + b - 1) // b,), (b,)


class SolverCompresible:
    """Estado y paso del solver compresible. Todo vive en la GPU.

    ``X, Y, info``  malla (vertices) e info del generador; con malla C se toma
                    pared + corte de `info["perfil"]`, con `topologia == "O"` la
                    costura periodica
    ``mach``        Mach de la corriente libre
    ``re``          Reynolds con la cuerda; None = Euler
    ``alfa``        angulo de ataque en grados (inclina la corriente)
    ``contorno``    dict sur/norte/oeste/este -> codigo o array de codigos por cara;
                    manda sobre lo deducido de `info`
    ``cfl``         CFL del pseudo-tiempo (rampa SER desde `cfl0`)
    ``dt``          paso fisico: None = estacionario (dt local); con valor, tiempo
                    dual BDF2 con `internas` iteraciones por paso
    ``dtype``       None = `precision_de_malla`
    """

    def __init__(self, X, Y, info=None, mach=0.8, re=None, alfa=0.0, contorno=None,
                 t_inf=288.15, pr=0.72, prt=0.9, turbulento=False, nu_tilde_inf=3.0,
                 cfl=200.0, cfl0=2.0, dt=None, internas=20, barridos=8, rojo_negro=True, orden=2,
                 dtype=None, referencia="u", tol_interna=0.0, cabeceo=None, pivote=None):
        if cp is None:
            raise RuntimeError("SolverCompresible necesita cupy")
        info = info or {}
        X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
        sol, geo = precision_de_malla(X, Y)
        if dtype is not None:
            sol = np.dtype(dtype)
            geo = np.dtype(np.float64) if sol == np.float64 else geo
        self.dtype = sol
        self.o = info.get("topologia") == "O"
        met = Metrica(cp.asarray(X, dtype=geo), cp.asarray(Y, dtype=geo), periodico=self.o)
        self.met = met.a(sol) if geo != sol else met
        self.info, self.mach, self.re = info, float(mach), re
        self.viscoso = re is not None
        if referencia not in ("u", "a"):
            raise ValueError("referencia: 'u' (|U_inf| = 1) o 'a' (a_inf = 1)")
        self.referencia = referencia
        # con 'a' el Re es el del Mach inicial y mu_inf queda fijo: Re crece con M, como en vuelo
        u0 = 1.0 if referencia == "u" else float(mach)
        self.mu_inf = u0 / float(re) if self.viscoso else 0.0
        self.suth = 110.4 / float(t_inf)          # Sutherland, S/T_inf
        self.pr, self.prt = float(pr), float(prt)
        self.alfa = float(alfa)
        ny, nx = self.ny, self.nx = self.met.ny, self.met.nx
        self.k = _kernels(sol)
        self.orden, self.barridos, self.rojo_negro = int(orden), int(barridos), bool(rojo_negro)
        self.cfl_max, self.cfl = float(cfl), float(cfl0)
        self.cfl0 = float(cfl0)
        self.dt, self.internas, self.tol_interna = dt, int(internas), float(tol_interna)

        self.t, self.om = 0.0, 0.0
        self.cabeceo = cabeceo
        if cabeceo is not None:
            if dt is None:
                raise ValueError("cabeceo: solo en tiempo dual (dt=...)")
            self.alfa = float(cabeceo(0.0)[0])
        a = np.radians(self.alfa)
        self.inf = cp.zeros(4, dtype=sol)
        self.acel = (0.0, 0.0)
        self.fijar_corriente(self.mach)
        self._preparar_giro(X, Y, info, pivote)

        # --- contornos ---
        ts = np.full(nx, PARED, np.int32)
        if "perfil" in info and not self.o:
            i0, i1 = info["perfil"]
            ts[:] = CORTE
            ts[i0:i1 - 1] = PARED
        lado = PERIODICO if self.o else LEJANO
        bc = dict(sur=ts, norte=LEJANO, oeste=lado, este=lado)
        bc.update(contorno or {})
        n_de = dict(sur=nx, norte=nx, oeste=ny, este=ny)
        self.bc = {k: cp.asarray(np.broadcast_to(np.asarray(v, np.int32), (n_de[k],)).copy())
                   for k, v in bc.items()}
        self.periodico = int(self.o or bool(np.all(np.asarray(bc["oeste"]) == PERIODICO)))

        # --- lineas eta: las columnas espejo del corte van juntas ---
        ts_h = np.broadcast_to(np.asarray(bc["sur"], np.int32), (nx,))
        corte = np.flatnonzero(ts_h == CORTE)
        izq = corte[corte < nx - 1 - corte]
        resto = [i for i in range(nx) if ts_h[i] != CORTE]
        la = np.concatenate([nx - 1 - izq, -np.ones(len(resto), int)]).astype(np.int32)
        lb = np.concatenate([izq, resto]).astype(np.int32)
        self.la, self.lb, self.nlin = cp.asarray(la), cp.asarray(lb), len(la)
        col = np.zeros(nx, np.int32)
        for l, (ca, cb) in enumerate(zip(la, lb)):
            col[cb] = l % 2
            if ca >= 0:
                col[ca] = l % 2
        self.color_de = cp.asarray(col)
        # (k, linea) de cada celda: `rhs_xi` escribe el termino independiente donde lo lee `sustituir`
        kc, lc = np.zeros(ny * nx, np.int32), np.zeros(ny * nx, np.int32)
        h = (len(la) + 1) // 2
        for l, (ca, cb) in enumerate(zip(la, lb)):
            cel = [(ny - 1 - k) * nx + ca for k in range(ny)] if ca >= 0 else []
            cel += [k * nx + cb for k in range(ny)]
            kc[cel], lc[cel] = np.arange(len(cel)), (l & 1) * h + (l >> 1)
        self.kc, self.lc = cp.asarray(kc), cp.asarray(lc)
        self.nk = nk = (2 if len(izq) else 1) * ny

        # --- memoria ---
        z = lambda *s: cp.zeros(s, dtype=sol)   # noqa: E731
        self.W = z(4, ny + 4, nx + 4)
        self.Fx, self.Fe = z(4, ny, nx + 1), z(4, ny + 1, nx)
        self.lx, self.le = z(ny, nx + 1), z(ny + 1, nx)
        self.R, self.D, self.dQ = z(4, ny, nx), z(ny, nx), z(4, ny, nx)
        self.Cp, self.Mi, self.La = (z(nk * self.nlin * 16) for _ in range(3))
        self.Rp, self.rhs = z(nk * self.nlin * 4), z(nk * self.nlin * 4)
        self.mut = z(ny + 4, nx + 4)              # mu_t con fantasmas (SA); 0 en laminar
        self.tau = z(2, nx)                       # flujo viscoso de cantidad de mov. en j=0
        self.Q = z(4, ny, nx)
        self.Q[0] = 1.0
        self.Q[1] = float(self.u_inf * np.cos(a))
        self.Q[2] = float(self.u_inf * np.sin(a))
        self.Q[3] = self.p_inf / (GAMMA - 1) + self.q_inf
        self.Qn = self.Qn1 = None
        self.NTn = self.NTn1 = None             # nu_tilde fisico de URANS (interior)

        # distancia a pared (SA y arranque); en rectangulos, el tramo PARED del sur
        info_d, self.d = info, None
        if "perfil" not in info:
            w = np.flatnonzero(ts_h == PARED)
            info_d = dict(perfil=(int(w[0]), int(w[-1]) + 2)) \
                if len(w) and np.all(np.diff(w) == 1) else None
        if info_d is not None:
            self.d = cp.asarray(tu.distancia_a_pared(Metrica(X, Y, periodico=self.o), info_d),
                                dtype=sol)
            if self.mach > 1 and "perfil" in info:
                # arranque con la velocidad frenada cerca del cuerpo (tanh(d/c)): el impulsivo
                # vacia la base de un romo supersonico (cilindro M 3: rho -> 1e-10 y diverge)
                f = cp.tanh(self.d)
                self.Q[1] *= f
                self.Q[2] *= f
                self.Q[3] = self.p_inf / (GAMMA - 1) + self.q_inf * f * f

        self.turbulento = bool(turbulento)
        if self.turbulento:
            if not self.viscoso:
                raise ValueError("turbulento pide re")
            if self.d is None:
                raise ValueError("SA en rectangulo: pared sur contigua")
            self.nt_inf = nu_tilde_inf * self.mu_inf
            c3 = nu_tilde_inf ** 3
            self.mut_inf = self.nt_inf * c3 / (c3 + tu.CONSTANTES["cv1"] ** 3)
            self.NT = cp.full((ny + 4, nx + 4), self.nt_inf, dtype=sol)
            self.RN, self.dN = z(ny, nx), z(ny, nx)
            self.CO, self.cpd = z(5, ny, nx), z(2, ny, nx)
            self.barridos_sa = 2
            self.primitivas()
            self._fantasmas_mean()
            self._mut()
        self.iter = 0
        self.res0 = None
        self.historia = []

    # ------------------------------------------------------------------
    def _preparar_giro(self, X, Y, info, pivote):
        """r = x - pivote en centros de celda y en las caras de los cuatro bordes (en el orden de
        los hilos de `fantasmas_sn`/`_oe`), y de la cara a las capas fantasma 1 y 2 (el espejo de
        las celdas 0 y 1): el lejano pone ahi U - Omega x r del campo lineal, no el de la cara
        (con el de la cara el error era O(Omega h) en el borde). Sin cabeceo, ceros."""
        ny, nx, sol = self.ny, self.nx, self.dtype
        if self.cabeceo is None:
            z = cp.zeros(4 * 2 * max(nx, ny + 4), dtype=sol)
            self.r_sn = self.r_oe = (z, z, z)
            return
        if pivote is None:
            g = fz.geometria_pared(self.met, info)
            pivote = (g["x"].min() + 0.25 * g["cuerda"], 0.0)
        self.pivote = tuple(float(c) for c in pivote)
        px, py = self.pivote
        jj = np.clip(np.arange(ny + 4) - 2, 0, ny - 1)
        cx_sn = np.r_[0.5 * (X[0, :-1] + X[0, 1:]), 0.5 * (X[-1, :-1] + X[-1, 1:])]
        cy_sn = np.r_[0.5 * (Y[0, :-1] + Y[0, 1:]), 0.5 * (Y[-1, :-1] + Y[-1, 1:])]
        cx_oe = np.r_[0.5 * (X[jj, 0] + X[jj + 1, 0]), 0.5 * (X[jj, -1] + X[jj + 1, -1])]
        cy_oe = np.r_[0.5 * (Y[jj, 0] + Y[jj + 1, 0]), 0.5 * (Y[jj, -1] + Y[jj + 1, -1])]
        xc = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:] + X[1:, 1:])
        yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:])
        # cara - centro de la celda espejo de la capa L (capa 1: celda 0; capa 2: celda 1)
        d_sn = [(np.r_[cx_sn[:nx] - xc[L], cx_sn[nx:] - xc[-1 - L]],
                 np.r_[cy_sn[:nx] - yc[L], cy_sn[nx:] - yc[-1 - L]]) for L in (0, 1)]
        d_oe = [(np.r_[cx_oe[:ny + 4] - xc[jj, L], cx_oe[ny + 4:] - xc[jj, -1 - L]],
                 np.r_[cy_oe[:ny + 4] - yc[jj, L], cy_oe[ny + 4:] - yc[jj, -1 - L]]) for L in (0, 1)]
        g = lambda a: cp.asarray(a, dtype=sol)      # noqa: E731
        self.r_sn = (g(cx_sn - px), g(cy_sn - py), g(np.concatenate([c for d in d_sn for c in d])))
        self.r_oe = (g(cx_oe - px), g(cy_oe - py), g(np.concatenate([c for d in d_oe for c in d])))
        self.rx_c = (self.met.xc - px).astype(sol)
        self.ry_c = (self.met.yc - py).astype(sol)

    def _mover(self, t):
        """Perfil en alfa(t): corriente libre girada y Omega_z = -alfa_punto.

        El cambio de Omega no va como termino de Euler (-dOmega/dt x r) sino re-expresando Q y
        Q^n en los ejes nuevos, exacto: w -= dOmega x r con rho y p fijos. Con el termino de
        Euler, un salto de Omega (la ley `seno` arranca de golpe con alfa_punto maximo) metia una
        vorticidad uniforme en todo el dominio, que Euler no disipa, y su trabajo implicito
        descuadraba la energia interna en (Omega r)^2: el Cl derivaba ciclo a ciclo. Dentro del
        paso Omega es fijo: quedan Coriolis y la centrifuga."""
        alfa, a_p, _ = self.cabeceo(t)
        dm = float(np.hypot(*self.acel))
        self.fijar_corriente(self.mach, alfa=float(alfa), dmdt=dm)
        om = -float(a_p)
        if om != self.om:
            for Q in (self.Q, self.Qn):
                if Q is not None:
                    _cambio_marco(Q, self.rx_c, self.ry_c, self._t(om - self.om))
        self.om = om

    def fijar_corriente(self, mach, alfa=None, dmdt=0.0):
        """Cambia el Mach (y alfa) de la corriente libre sin tocar Q.

        Con referencia 'a' (a_inf = 1) el aire es el mismo y |U_inf| = M; `dmdt` != 0 mete la
        fuerza ficticia del sistema que acelera, rho dU/dt, con la que la corriente libre
        U(t) = U0 + a t es solucion exacta. Con 'u' cambiar M es cambiar p_inf.
        """
        if dmdt and self.referencia != "a":
            raise ValueError("aceleracion: solo con referencia='a'")
        self.mach = float(mach)
        if alfa is not None:
            self.alfa = float(alfa)
        a = np.radians(self.alfa)
        if self.referencia == "u":
            self.u_inf, self.p_inf, self.gm2 = 1.0, 1.0 / (GAMMA * self.mach ** 2), GAMMA * self.mach ** 2
        else:
            self.u_inf, self.p_inf, self.gm2 = self.mach, 1.0 / GAMMA, GAMMA
        self.q_inf = 0.5 * self.u_inf ** 2
        self.w_inf = np.array([1.0, self.u_inf * np.cos(a), self.u_inf * np.sin(a), self.p_inf])
        self.inf[...] = cp.asarray(self.w_inf, dtype=self.inf.dtype)
        self.acel = (float(dmdt) * np.cos(a), float(dmdt) * np.sin(a))

    def _t(self, v):
        return self.dtype.type(v)

    def _residuo(self, cfl=1.0, idt=0.0):
        """W, fantasmas, flujos, R y D. R = sum de flujos salientes (sin dividir por J)."""
        k, m, ny, nx = self.k, self.met, self.ny, self.nx
        I = np.int32
        k["primitivas"](*_rejilla(ny * nx), (self.Q, self.W, I(ny), I(nx)))
        self._fantasmas_mean()
        mco2 = self._t(self.mach ** 2)
        bc, t = self.bc, self._t
        for d, S, F, L, n, ta, tb, Sc, V in (
                (0, (m.Sx_xi, m.Sy_xi), self.Fx, self.lx, ny * (nx + 1), bc["oeste"], bc["este"],
                 (m.Sx_eta_f, m.Sy_eta_f), m.V_xi),
                (1, (m.Sx_eta, m.Sy_eta), self.Fe, self.le, (ny + 1) * nx, bc["sur"], bc["norte"],
                 (m.Sx_xi_f, m.Sy_xi_f), m.V_eta)):
            k["flujos"](*_rejilla(n), (self.W, S[0], S[1], F, L, ta, tb, Sc[0], Sc[1], V,
                                       self.mut, I(d), I(ny), I(nx), mco2, I(self.orden),
                                       t(self.mu_inf), t(self.gm2), t(self.suth),
                                       t(self.pr), t(self.prt), self.tau))
        k["residuo"](*_rejilla(ny * nx), (self.Fx, self.Fe, self.lx, self.le, m.J, self.R,
                                          self.D, self._t(cfl), self._t(idt), I(ny), I(nx)))

    def _fantasmas_mean(self):
        k, m, I, ny, nx = self.k, self.met, np.int32, self.ny, self.nx
        k["fantasmas_sn"](*_rejilla(2 * nx), (self.W, m.Sx_eta, m.Sy_eta, self.bc["sur"],
                                              self.bc["norte"], self.inf, I(self.viscoso), I(ny), I(nx),
                                              self.r_sn[0], self.r_sn[1], self._t(self.om), self.r_sn[2]))
        k["fantasmas_oe"](*_rejilla(2 * (ny + 4)), (self.W, m.Sx_xi, m.Sy_xi, self.bc["oeste"],
                                                    self.bc["este"], self.inf, I(self.viscoso), I(ny), I(nx),
                                                    self.r_oe[0], self.r_oe[1], self._t(self.om), self.r_oe[2]))

    def _escalar(self, A, a_inf):
        k, m, I, ny, nx, t = self.k, self.met, np.int32, self.ny, self.nx, self._t
        k["esc_sn"](*_rejilla(2 * nx), (A, self.W, m.Sx_eta, m.Sy_eta, self.bc["sur"],
                                        self.bc["norte"], t(a_inf), I(ny), I(nx)))
        k["esc_oe"](*_rejilla(2 * (ny + 4)), (A, self.W, m.Sx_xi, m.Sy_xi, self.bc["oeste"],
                                              self.bc["este"], t(a_inf), I(ny), I(nx)))

    def _mut(self):
        I, t = np.int32, self._t
        self.k["sa_mut"](*_rejilla(self.ny * self.nx), (
            self.W, self.NT, self.mut, t(self.mu_inf), t(self.gm2), t(self.suth),
            I(self.ny), I(self.nx)))
        self._escalar(self.mut, self.mut_inf)

    def _sa(self, cfl, idt=0.0):
        """Un paso implicito de SA con el W, los flujos masicos y las lam del medio.

        Con `idt` (tiempo dual): rho J (3 nt - 4 nt^n + nt^{n-1}) / (2 dt) al residuo y su
        derivada a la diagonal, como el BDF2 de las medias (Euler atras en el primer paso).
        La produccion usa la vorticidad del marco del perfil: en cabeceo difiere de la
        absoluta en 2 Omega (CT5: 0.014 frente a ~1e3 en la capa), despreciable.
        """
        k, m, I, t, ny, nx, bc = self.k, self.met, np.int32, self._t, self.ny, self.nx, self.bc
        self._escalar(self.NT, self.nt_inf)
        k["sa_residuo"](*_rejilla(ny * nx), (
            self.W, self.NT, self.Fx, self.Fe, m.Sx_xi, m.Sy_xi, m.Sx_eta, m.Sy_eta, m.V_xi,
            m.V_eta, m.J, self.d, self.lx, self.le, bc["sur"], bc["norte"], bc["oeste"],
            bc["este"], self.RN, self.CO, t(cfl), t(self.mu_inf), t(self.gm2),
            t(self.suth), I(self.periodico), I(ny), I(nx)))
        if idt:
            rj = self.W[0, 2:-2, 2:-2] * m.J * idt
            nt = self.NT[2:-2, 2:-2]
            if self.NTn1 is None:
                self.RN += rj * (nt - self.NTn)
                self.CO[0] += rj
            else:
                self.RN += rj * (1.5 * nt - 2.0 * self.NTn + 0.5 * self.NTn1)
                self.CO[0] += 1.5 * rj
        self.dN.fill(0)
        for _ in range(self.barridos_sa):
            for c in (0, 1):
                k["sa_lineas"](*_rejilla((self.nlin + 1) // 2, 32), (
                    self.CO, self.RN, self.dN, self.cpd[0], self.cpd[1], self.la, self.lb,
                    I(self.nlin), I(c), I(self.periodico), I(ny), I(nx)))
        k["sa_actualizar"](*_rejilla(ny * nx), (self.NT, self.dN, I(ny), I(nx)))

    def _implicito(self, cfl, idt=0.0):
        """Un paso de pseudo-tiempo: R, DPLR y actualizacion. Devuelve |R_rho|_2."""
        self._residuo(cfl, idt)
        if idt:
            # tiempo dual BDF2: J (3Q - 4Q^n + Q^{n-1}) / (2 dt) va al residuo
            if self.Qn1 is None:        # primer paso: Euler atras (BDF2 con Q^{n-1} = Q^n no es consistente)
                self.R += self.met.J * (self.Q - self.Qn) * idt
            else:
                self.R += self.met.J * (1.5 * self.Q - 2.0 * self.Qn + 0.5 * self.Qn1) * idt
        if self.acel != (0.0, 0.0):
            _fuente_acel(self.Q, self.met.J, self._t(self.acel[0]), self._t(self.acel[1]), self.R)
        if self.om != 0.0:
            _fuente_giro(self.Q, self.met.J, self.rx_c, self.ry_c, self._t(self.om), self.R)
        k, m, I = self.k, self.met, np.int32
        ny, nx, bc = self.ny, self.nx, self.bc
        k["bloques_linea"](*_rejilla(self.nk * self.nlin), (
            self.W, m.Sx_xi, m.Sy_xi, m.Sx_eta, m.Sy_eta, self.lx, self.le, self.D,
            self.La, self.Mi, self.Cp, self.la, self.lb, bc["sur"], bc["norte"], bc["oeste"],
            bc["este"], I(self.viscoso), I(self.nlin), I(self.nk), I(self.periodico), I(ny), I(nx)))
        k["factorizar"](*_rejilla(4 * self.nlin, 16), (self.La, self.Mi, self.Cp, self.la,
                                                      I(self.nlin), I(ny)))
        self.dQ.fill(0)
        for _ in range(self.barridos):
            for c in ((0, 1) if self.rojo_negro else (-1,)):
                k["rhs_xi"](*_rejilla(ny * nx), (self.W, m.Sx_xi, m.Sy_xi, self.lx, self.R,
                                                 self.dQ, self.rhs, self.color_de, self.kc,
                                                 self.lc, I(self.nlin), I(c),
                                                 I(self.periodico), I(ny), I(nx)))
                k["sustituir"](*_rejilla(4 * (self.nlin if c < 0 else (self.nlin + 1) // 2), 8), (
                    self.La, self.Mi, self.Cp, self.rhs, self.dQ, self.Rp, self.la, self.lb,
                    I(self.nlin), I(c), I(ny), I(nx)))
        k["actualizar"](*_rejilla(self.ny * self.nx), (self.Q, self.dQ, I(self.ny * self.nx)))
        if self.turbulento:
            self._sa(cfl, idt)
            self.primitivas()
            self._fantasmas_mean()
            self._mut()
        return cp.sqrt(cp.mean((self.R[0] / m.J) ** 2))

    ESTADO = ("Q", "NT", "Qn", "Qn1", "NTn", "NTn1")
    ESCALARES = ("iter", "res0", "cfl", "t", "om", "alfa", "mach")

    def estado(self):
        """Lo que cambia de un paso a otro (numpy), para reanudar bit a bit con `poner_estado`."""
        d = {k: cp.asnumpy(getattr(self, k)) for k in self.ESTADO if getattr(self, k, None) is not None}
        d.update({k: np.asarray(np.nan if getattr(self, k) is None else getattr(self, k)) for k in self.ESCALARES})
        d["acel"] = np.asarray(self.acel if hasattr(self, "acel") else (0.0, 0.0))
        return d

    def poner_estado(self, d):
        self.fijar_corriente(float(d["mach"]), float(d["alfa"]))
        self.acel = tuple(float(a) for a in d["acel"])
        for k in self.ESTADO:
            setattr(self, k, cp.asarray(d[k]) if k in d else None)
        for k in self.ESCALARES:
            v = d[k].item()
            setattr(self, k, None if k == "res0" and v != v else (int(v) if k == "iter" else float(v)))
        self.primitivas()
        if self.turbulento:
            self._fantasmas_mean()
            self._mut()

    def paso(self):
        """Estacionario: una iteracion con CFL por SER. Con `dt`: un paso fisico completo."""
        if self.dt is None:
            r = float(self._implicito(self.cfl))
            if self.res0 is None or self.iter < 20:   # el arranque uniforme da R casi nulo
                self.res0 = max(r, self.res0 or 0.0)
            # SER: CFL = CFL0 R0/R, sin crecer mas de x1.2 por iteracion ni caer de CFL0
            self.cfl = min(self.cfl_max, 1.2 * self.cfl, max(self.cfl0, self.cfl0 * self.res0 / r))
            self.iter += 1
            return r / self.res0
        if self.cabeceo is not None:            # la corriente y Omega, al nivel nuevo
            self._mover(self.t + self.dt)
        self.Qn1 = self.Qn
        self.Qn = self.Q.copy()
        if self.turbulento:
            self.NTn1 = self.NTn
            self.NTn = self.NT[2:-2, 2:-2].copy()
        r0 = None
        for n in range(self.internas):
            r = self._implicito(self.cfl_max, 1.0 / self.dt)
            # con tol_interna: corta al bajar el residuo interno; lee r cada 4 (sincroniza)
            if self.tol_interna and (n == 0 or n % 4 == 3):
                r = float(r)
                r0 = r0 or r
                if r < self.tol_interna * r0:
                    break
        self.internas_usadas = n + 1
        self.iter += 1
        self.t += self.dt
        return float(r)

    def rk3(self, cfl=0.8, local=True):
        """RK3-SSP explicito (referencia y casos dependientes del tiempo como Sod).

        Devuelve el dt usado (global si `local=False`)."""
        J = self.met.J

        def L():
            self._residuo()
            dt = cfl * J / (2.0 * self.D)          # D = 2 sum(lam) con cfl=1
            return -self.R / J, dt if local else float(dt.min())
        Q0 = self.Q.copy()
        f, dt = L()
        self.Q = Q0 + dt * f
        f, _ = L()
        self.Q = 0.75 * Q0 + 0.25 * (self.Q + dt * f)
        f, _ = L()
        self.Q = Q0 / 3.0 + 2.0 / 3.0 * (self.Q + dt * f)
        self.iter += 1
        return dt

    # ------------------------------------------------------------------
    def primitivas(self):
        """(rho, u, v, p) por celda, en la GPU."""
        self.k["primitivas"](*_rejilla(self.ny * self.nx),
                             (self.Q, self.W, np.int32(self.ny), np.int32(self.nx)))
        w = self.W[:, 2:-2, 2:-2]
        return w[0], w[1], w[2], w[3]

    def mach_local(self):
        r, u, v, p = self.primitivas()
        return cp.sqrt((u * u + v * v) * r / (GAMMA * p))

    def coeficientes(self):
        """Cl, Cd, Cm por los flujos de la cara de pared: la fuerza que el esquema le da al fluido."""
        self._residuo()
        g = fz.geometria_pared(self.met, self.info)
        c = fz._celdas_perfil(self.info) if "perfil" in self.info else np.ones(self.nx, bool)
        fx = -fz._host(self.Fe[1, 0])[c]
        fy = -fz._host(self.Fe[2, 0])[c]
        a = np.radians(self.alfa)
        q = self.q_inf * g["cuerda"]
        x0 = g["x"].min() + 0.25 * g["cuerda"]
        Cl = float((-np.sin(a) * fx + np.cos(a) * fy).sum()) / q
        Cd = float((np.cos(a) * fx + np.sin(a) * fy).sum()) / q
        # convenio estandar, positivo a encabritar: -(x - x0) fy + y fx
        Cm = float((g["y"] * fx - (g["x"] - x0) * fy).sum()) / (q * g["cuerda"])
        return Cl, Cd, Cm

    def pared(self):
        """Por celda de pared: x, Cp, Cf (cortante en la direccion de la cara) e y+."""
        r, u, v, p = (fz._host(a[0]) for a in self.primitivas())
        if "perfil" in self.info:
            g, c = fz.geometria_pared(self.met, self.info), fz._celdas_perfil(self.info)
        else:                                       # rectangulo: toda la fila j=0
            c = np.ones(self.nx, bool)
            g = {k: 0.5 * (fz._host(a[0, 1:]) + fz._host(a[0, :-1]))
                 for k, a in (("x", self.met.X), ("y", self.met.Y))}
        Sx, Sy = (fz._host(a[0])[c] for a in (self.met.Sx_eta, self.met.Sy_eta))
        ds = np.hypot(Sx, Sy)
        tx, ty = (fz._host(self.tau[k])[c] / ds for k in (0, 1))
        # tangente a la cara, en el sentido de i creciente
        ex, ey = Sy / ds, -Sx / ds
        tw = tx * ex + ty * ey                      # sobre el cuerpo (tau.S), sentido +i
        r, p = r[c], p[c]
        T = self.gm2 * p / r
        mu = self.mu_inf * T ** 1.5 * (1 + self.suth) / (T + self.suth) if self.viscoso else 0 * T
        h = fz._host(self.met.J[0])[c] / ds        # alto de la celda de pared
        ut = np.sqrt(np.abs(tw) / r)
        ymas = r * ut * 0.5 * h / np.maximum(mu, 1e-300) if self.viscoso else 0 * h
        return dict(x=g["x"], y=g["y"], cp=(p - self.p_inf) / self.q_inf, cf=tw / self.q_inf, y_mas=ymas, T=T)

    def cp_pared(self):
        """(x, Cp) en las celdas de pared."""
        _, _, _, p = self.primitivas()
        g = fz.geometria_pared(self.met, self.info)
        c = fz._celdas_perfil(self.info) if "perfil" in self.info else np.ones(self.nx, bool)
        return g["x"], (fz._host(p[0])[c] - self.p_inf) / self.q_inf

    def campos(self):
        r, u, v, p = self.primitivas()
        baja = lambda a: np.asarray(a.get(), dtype=float)   # noqa: E731
        out = {"rho": baja(r), "u": baja(u), "v": baja(v), "p": baja(p),
               "mach": baja(self.mach_local())}
        if self.turbulento:
            out["nu_tilde"] = baja(self.NT[2:-2, 2:-2])
            out["mu_t"] = baja(self.mut[2:-2, 2:-2])
        return out

    def correr(self, iters, tol=1e-8, tol_cl=1e-4, tol_cd=1e-5, cada=100, traza=None):
        """Estacionario: hasta `iters`, residuo relativo < `tol`, o Cl y Cd quietos.

        Fuerzas quietas = tres muestras seguidas (cada `cada` iteraciones) con |dCl| < tol_cl
        y |dCd| < tol_cd. Con MUSCL limitado el residuo cicla en el remanso a ~1e-3 mientras
        las fuerzas ya no se mueven en la cuarta cifra: manda la fuerza, como en el incompresible.
        """
        quietas = 0
        ant = None
        for n in range(iters):
            r = self.paso()
            if not np.isfinite(r):
                raise FloatingPointError("divergido en la iteracion %d" % self.iter)
            if (n + 1) % cada == 0 or r < tol:
                f = self.coeficientes() if "perfil" in self.info else (np.nan,) * 3
                self.historia.append((self.iter, r, self.cfl) + f)
                if traza is not None:
                    traza(self, r)
                if r < tol:
                    break
                if ant is not None and abs(f[0] - ant[0]) < tol_cl and abs(f[1] - ant[1]) < tol_cd:
                    quietas += 1
                    if quietas >= 3:
                        break
                else:
                    quietas = 0
                ant = f
        return self.historia
