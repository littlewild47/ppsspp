#pragma once
// STV_PARTICULA_v1 (arco CoO 60, 2026-12-30)
//
// El humo y el fuego de God of War son cientos de rectangulos mezclados y apilados. Medido en Chains of Olympus
// (cuadros pesados de la pelea de la ranura 5): el humo ocupa 4-6 de las 14 pantallas de fragmentos visibles y el
// 63-71 % de esos fragmentos no cambia NINGUN pixel (alfa de textura * alfa de vertice < 0,5/255).
//
// Al cargar una textura chica con alfa se guarda, por nivel de alfa, la caja de texeles que llegan a ese nivel. Al
// dibujar un triangulo con mezcla por alfa que no escribe profundidad ni stencil, se lo recorta en el espacio de la
// textura contra la caja del nivel que su alfa de vertice necesita para mover un color 8 bits. Afuera de la caja
// la mezcla devuelve el destino sin cambios.
//
// debug.stv.particula: 0 apagado, 1 encendido (defecto), 2 encendido + estadisticas. Respeta STV_AB_v1.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace StvParticula {

enum { MAX_LADO = 256, NIVELES = 256, MAX_INDICES = 3 * 4096 };

struct Cajas {
	// n: texeles con alfa >= n (el 0 no se usa). x1 > x2: ninguno. Incluidos los dos extremos.
	int16_t x1[NIVELES], y1[NIVELES], x2[NIVELES], y2[NIVELES];
	int w = 0, h = 0;

	// px: 8888 con el alfa en el byte alto.
	void Calcular(const uint32_t *px, int ancho, int alto, int paso) {
		w = ancho; h = alto;
		for (int n = 0; n < NIVELES; n++) { x1[n] = y1[n] = 32767; x2[n] = y2[n] = -1; }
		for (int y = 0; y < alto; y++) {
			for (int x = 0; x < ancho; x++) {
				const int a = px[y * paso + x] >> 24;
				if (!a) continue;
				const int n = a;
				if (x < x1[n]) x1[n] = x;
				if (x > x2[n]) x2[n] = x;
				if (y < y1[n]) y1[n] = y;
				if (y > y2[n]) y2[n] = y;
			}
		}
		// Un nivel incluye a los mas opacos.
		for (int n = NIVELES - 2; n >= 0; n--) {
			x1[n] = std::min(x1[n], x1[n + 1]); y1[n] = std::min(y1[n], y1[n + 1]);
			x2[n] = std::max(x2[n], x2[n + 1]); y2[n] = std::max(y2[n], y2[n + 1]);
		}
	}
};

struct Rect { float u1, v1, u2, v2; };

// La caja en UV para un alfa de vertice (0-255). false: ningun texel alcanza, el triangulo no cambia nada.
// recorta queda en false si la caja es la textura entera.
inline bool CajaUV(const Cajas &c, int alfaVertice, bool clampU, bool clampV, Rect *r, bool *recorta) {
	*recorta = true;
	if (alfaVertice <= 0) return false;
	// Alfa de textura minimo para mover un color: 0,5/255. Se usa 0,48 de margen.
	const float minimo = 0.48f * 255.0f / (float)alfaVertice;
	if (minimo > 255.0f) return false;
	const int n = std::max(1, (int)std::ceil(minimo));
	if (c.x2[n] < 0) return false;
	// Con filtro lineal un texel i llega a las muestras con u*w en (i - 0,5, i + 1,5); 1/8 de texel de margen.
	const float m1 = 0.625f, m2 = 1.625f;
	const float inf = INFINITY;
	r->u1 = c.x1[n] <= 0 ? -inf : (c.x1[n] - m1) / c.w;
	r->u2 = c.x2[n] >= c.w - 1 ? inf : (c.x2[n] + m2) / c.w;
	r->v1 = c.y1[n] <= 0 ? -inf : (c.y1[n] - m1) / c.h;
	r->v2 = c.y2[n] >= c.h - 1 ? inf : (c.y2[n] + m2) / c.h;
	// Repetida, la columna de un borde tambien se ve pegada al borde opuesto.
	if (!clampU && (c.x1[n] <= 0 || c.x2[n] >= c.w - 1)) { r->u1 = -inf; r->u2 = inf; }
	if (!clampV && (c.y1[n] <= 0 || c.y2[n] >= c.h - 1)) { r->v1 = -inf; r->v2 = inf; }
	*recorta = r->u1 != -inf || r->u2 != inf || r->v1 != -inf || r->v2 != inf;
	return true;
}

struct V { float u, v, x, y, z; };

inline bool Menor(const V &a, const V &b) { return memcmp(&a, &b, sizeof(V)) < 0; }

// El corte de una arista se calcula siempre desde el mismo extremo: los dos triangulos que la comparten sacan el
// mismo vertice, bit por bit, y no aparecen grietas.
inline V Corte(const V &p, const V &q, int eje, float k) {
	const V &a = Menor(p, q) ? p : q, &b = Menor(p, q) ? q : p;
	const float da = eje ? a.v : a.u, db = eje ? b.v : b.u;
	const float t = (k - da) / (db - da);
	V r = { a.u + (b.u - a.u) * t, a.v + (b.v - a.v) * t, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t };
	if (eje) r.v = k; else r.u = k;
	return r;
}

// Recorta el triangulo p (3 vertices) contra r. Deja hasta 7 vertices en out y devuelve cuantos.
inline int Recortar(const V *p, const Rect &r, V *out) {
	V a[8], b[8];
	int n = 3;
	memcpy(a, p, 3 * sizeof(V));
	V *in = a, *sal = b;
	for (int plano = 0; plano < 4 && n >= 3; plano++) {
		const int eje = plano >> 1;
		const bool mayor = !(plano & 1);
		const float k = plano == 0 ? r.u1 : plano == 1 ? r.u2 : plano == 2 ? r.v1 : r.v2;
		if (std::isinf(k)) continue;
		int m = 0;
		for (int i = 0; i < n; i++) {
			const V &s = in[i], &e = in[i + 1 == n ? 0 : i + 1];
			const float ds = eje ? s.v : s.u, de = eje ? e.v : e.u;
			const bool is = mayor ? ds >= k : ds <= k, ie = mayor ? de >= k : de <= k;
			if (is) sal[m++] = s;
			if (is != ie) sal[m++] = Corte(s, e, eje, k);
		}
		n = m;
		std::swap(in, sal);
	}
	if (n < 3) return 0;
	memcpy(out, in, n * sizeof(V));
	return n;
}

inline double Area(const V *v, int c) {
	double s = 0;
	for (int i = 1; i + 1 < c; i++) s += std::fabs((v[i].u - v[0].u) * (v[i + 1].v - v[0].v) - (v[i + 1].u - v[0].u) * (v[i].v - v[0].v));
	return s;
}

struct Stats { int draws = 0, conCaja = 0, tri = 0, fuera = 0, recortados = 0, enteros = 0, raros = 0, motivo[4] = {}, texSi = 0, texTot = 0; double uvAntes = 0, uvDespues = 0; };
inline Stats &St() { static Stats s; return s; }
inline int &Modo() { static int m = 1; return m; }

}  // namespace StvParticula
