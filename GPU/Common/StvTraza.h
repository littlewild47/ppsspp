#pragma once
// STV_TRAZA_v1 (instrumento): linea de tiempo del cuadro entre EmuThread y el hilo del GE. debug.stv.traza=N (N distinto
// cada vez) graba 6 flips y los escribe al log, una linea "TZ" por evento: us, hilo (E/W), letra, dato, tick emulado (us).
#include <atomic>
#include <cstdint>
#include <cstdio>
#include "Common/StvProp.h"
#include "Common/TimeUtil.h"
#include "Core/CoreTiming.h"
#include "Core/MIPS/MIPS.h"
#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace stvtraza {
struct Ev { double t; uint64_t emu; uint32_t dato; char c; char hilo; };
inline constexpr int kMax = 6000;
inline Ev g_ev[kMax];
inline std::atomic<int> g_n{0};
inline std::atomic<bool> g_on{false};
inline int g_pedido = 0, g_flips = 0;

inline void Anotar(char c, uint32_t dato = 0, bool worker = false) {
	if (!g_on.load(std::memory_order_relaxed))
		return;
	const int i = g_n.fetch_add(1, std::memory_order_relaxed);
	if (i < kMax)
		g_ev[i] = Ev{ time_now_d(), worker ? 0 : (uint64_t)CoreTiming::GetGlobalTimeUs(), dato, c, worker ? 'W' : 'E' };
}

// En cada flip, solo EmuThread.
inline void Flip() {
#if defined(__ANDROID__)
	if (g_on.load(std::memory_order_relaxed)) {
		if (++g_flips < 6)
			return;
		g_on = false;
		const int n = std::min(g_n.load(), kMax);
		for (int i = 0; i < n; i++)
			__android_log_print(ANDROID_LOG_INFO, "STV", "TZ %.0f %c %c %08x %llu", (g_ev[i].t - g_ev[0].t) * 1e6, g_ev[i].hilo, g_ev[i].c, g_ev[i].dato, (unsigned long long)g_ev[i].emu);
		return;
	}
	static int cada = 0;
	if (++cada % 30)
		return;
	const int p = StvPropDef("debug.stv.traza", 0);
	if (p != g_pedido) {
		g_pedido = p;
		if (p) { g_n = 0; g_flips = 0; g_on = true; }
	}
#endif
}
}  // namespace stvtraza
