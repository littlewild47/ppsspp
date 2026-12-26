// Copyright (c) 2012- PPSSPP Project.

// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 2.0 or later versions.

// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License 2.0 for more details.

// A copy of the GPL 2.0 should have been included with the program.
// If not, see http://www.gnu.org/licenses/

// Official git repository and contact information can be found at
// https://github.com/hrydgard/ppsspp and http://www.ppsspp.org/.

#include <list>
#include <map>
#include <vector>
#include <mutex>

#include "Common/Serialize/Serializer.h"
#include "Common/Serialize/SerializeFuncs.h"
#include "Common/Serialize/SerializeList.h"
#include "Common/Serialize/SerializeMap.h"
#include "Core/HLE/HLE.h"
#include "Core/HLE/ErrorCodes.h"
#include "Core/HLE/FunctionWrappers.h"
#include "Core/MIPS/MIPS.h"
#include "Core/Core.h"
#include "Core/CoreParameter.h"
#include "Core/CoreTiming.h"
#include "Core/MemMapHelpers.h"
#include "Core/Reporting.h"
#include "Core/System.h"
#include "Core/HLE/sceGe.h"
#include "Core/HLE/sceKernelMemory.h"
#include "Core/HLE/sceKernelThread.h"
#include "Core/HLE/sceKernelInterrupt.h"
#include "Core/HLE/KernelWaitHelpers.h"
#include "GPU/GPUState.h"
#include "GPU/GPUCommon.h"
#include <optional>
#include "ext/xxhash.h"
#include "Common/StvProp.h"
#include "Common/TimeUtil.h"
#if PPSSPP_PLATFORM(ANDROID)
#include <android/log.h>
#endif

#include "Common/StvMedidor.h"
#include "GPU/Common/StvGeThread.h"  // STV_GE_THREAD_v1

static const int LIST_ID_MAGIC = 0x35000000;

// STV_GE_THREAD_v1: el punto unico por el que se continua la cola de listas.
// Reemplaza a los gpu->ProcessDLQueue() sueltos de las syscalls y del handler
// de interrupcion: nivel 0 ejecuta inline identico a upstream; nivel 1 postea
// la orden al worker y espera la terminacion aca mismo; nivel 2 postea y
// vuelve. El camino hleSplitSyscallOverGe es de debugger (ShouldSplitOverGe ==
// NeedsSlowInterpreter() || breakpoints): se conserva tal cual, con una
// barrera previa por si la palanca del debugger se prendio con una pasada del
// worker en vuelo — el split ejecuta ProcessDLQueue en el EmuThread via
// CORE_RUNNING_GE y no puede convivir con el worker.
static void ProcessDLQueueFromSyscall();

static void StvGeDespacharCola(bool permitirSplit) {
	// SIN guarda fina A PROPOSITO: esta funcion no toca el estado protegido
	// (solo despacha), y sostener el fino aca seria mortal — Barrera() ESPERA a
	// que el worker termine, y el worker necesita el fino para terminar.
	// El inventario me la marco por error de atribucion; verificado con awk
	// sobre el cuerpo real: 0 accesos a ge_pending_cb.
	if (stvge::NivelActivo() == 0 || gpu->StvGeExigeInline()) {
		stvge::Barrera();
		if (permitirSplit) {
			ProcessDLQueueFromSyscall();
		} else if (gpu->ProcessDLQueue() == DLResult::DebugBreak) {
			// There's no syscall to split over the GE here, so if the GE debugger stops the list, the core
			// loop takes it from there.
			Core_EnterGeSteppingOutsideSyscall();
		}
		return;
	}
	stvge::DespacharProcessDLQueue();
}

static PspGeCallbackData ge_callback_data[16];
static bool ge_used_callbacks[16] = {0};

typedef std::vector<SceUID> WaitingThreadList;
static std::map<int, WaitingThreadList> listWaitingThreads;
static WaitingThreadList drawWaitingThreads;

struct GeInterruptData {
	int listid;
	u32 pc;
	u32 cmd;
};

static std::list<GeInterruptData> ge_pending_cb;

// STV_AVISO_v1 (2026-12-26): el aviso de fin de lista, adelantado. El juego espera el aviso de la primera lista del cuadro para
// seguir con la logica del siguiente, y el hilo del GE tarda en llegar al final: 1 a 2,5 ms por cuadro sin nada que hacer
// (Spider-Man 3). Si el juego ya no tiene que correr y la lista en curso esta entera (sin stall), se llama YA a su funcion
// de fin; la contabilidad (COMPLETED, sacarla de la cola, despertar a ListSync/DrawSync) queda para el final real, que no la
// vuelve a llamar. El dato que recibe la funcion esta al final de la lista: se usa el de la ultima vez que corrio la misma.
// RIESGO: el juego puede reescribir memoria que la lista todavia lee. "pisadas" cuenta las listas en que la parte que faltaba leer
// al avisar cambio antes de que el hilo del GE llegara al final (lo mira el, al terminar).
struct StvAvisoPrev { u16 token; u32 pc; };
static std::map<u32, StvAvisoPrev> g_avisoPrev;   // por direccion de lista
static int g_avisoEnCurso = -1;
struct StvAvisada { bool si; u16 token; u32 pc; u32 ini; u64 hash; };
static StvAvisada g_avisada[64];
static u32 g_avisoN = 0, g_avisoFallos = 0, g_avisoPisadas = 0, g_avisoSinDato = 0;
static u64 g_avisoFalta = 0;   // bytes de lista sin leer al avisar

static void StvAvisoLimpiar() {
	g_avisoEnCurso = -1;
	for (auto &a : g_avisada)
		a.si = false;
}
// Instrumento (debug.stv.ge.aviso=2): foto de la lista al avisar y, al terminar el hilo del GE, que cambio.
static std::vector<u8> g_avisoFoto;
static u32 g_avisoFotoIni = 0, g_avisoFotoFin = 0, g_avisoFotoPc = 0;
static double g_avisoFotoT = 0;
static void StvAvisoFoto(u32 ini, u32 fin, u32 pc) {
	if (StvPropDef("debug.stv.ge.aviso", 0) != 2 || fin <= ini || fin - ini > 0x100000)
		return;
	g_avisoFotoIni = ini; g_avisoFotoFin = fin; g_avisoFotoPc = pc; g_avisoFotoT = time_now_d();
	g_avisoFoto.assign(Memory::GetPointerUnchecked(ini), Memory::GetPointerUnchecked(ini) + (fin - ini));
}
static void StvAvisoComparar(const StvAvisada &a) {
	if (g_avisoFoto.empty())
		return;
	const u8 *m = Memory::GetPointerUnchecked(g_avisoFotoIni);
	int n = 0; u32 lo = 0, hi = 0;
	for (size_t i = 0; i < g_avisoFoto.size(); i += 4) {
		if (memcmp(m + i, &g_avisoFoto[i], 4)) { if (!n++) lo = g_avisoFotoIni + (u32)i; hi = g_avisoFotoIni + (u32)i; }
	}
	const bool dentro = g_avisoFotoPc >= g_avisoFotoIni && g_avisoFotoPc < g_avisoFotoFin;
	if (n && (!dentro || hi >= g_avisoFotoPc))
		g_avisoPisadas++;
#if PPSSPP_PLATFORM(ANDROID)
	static int c = 0;
	if (++c % 16 == 0)
		__android_log_print(ANDROID_LOG_INFO, "STV", "AVF lista %08x-%08x pc=%08x%s cambiadas=%d %08x-%08x en %.0f us", g_avisoFotoIni, g_avisoFotoFin, g_avisoFotoPc, dentro ? "" : " (fuera)", n, lo, hi, (time_now_d() - g_avisoFotoT) * 1e6);
#endif
	g_avisoFoto.clear();
}
static u64 StvAvisoHash(u32 ini, u32 fin) {
	return fin > ini && fin - ini < 0x100000 && Memory::IsValidRange(ini, fin - ini) ? XXH3_64bits(Memory::GetPointerUnchecked(ini), fin - ini) : 0;
}
static int geSyncEvent;
static int geInterruptEvent;
static int geCycleEvent;

// Runs the display list queue from inside a syscall. With the GE debugger active, the syscall is split
// over the GE, so the core loop can stop in a list.
static void ProcessDLQueueFromSyscall() {
	if (gpu->ShouldSplitOverGe()) {
		hleSplitSyscallOverGe();
		return;
	}
	if (gpu->ProcessDLQueue() == DLResult::DebugBreak) {
		// A GE break was asked for (from the debugger's own thread) after the check above. Split now:
		// Core_SwitchToGe() sees the list stopped and enters stepping.
		hleSplitSyscallOverGe();
	}
}

class GeIntrHandler : public IntrHandler {
public:
	GeIntrHandler() : IntrHandler(PSP_GE_INTR) {}

	bool run(PendingInterrupt& pend) override {
		// STV_GE_THREAD_v1: este cuerpo lee y ESCRIBE dls[] (dl->state =
		// COMPLETED) mientras el worker puede estar corriendo otra lista:
		// candado hasta antes del despacho final, que se suelta explicitamente
		// porque el despacho en nivel 1 espera al worker (deadlock si lo
		// tuvieramos tomado). Los returns tempranos lo sueltan por RAII.
		// STV_MEDIDOR: esta toma NO pasa por CandadoGe, asi que el medidor no la
		// veia y su costo aparecia como "resto" — el campo que existe justo para
		// declarar lo que no se cronometra. La traza off-CPU la señalo como EL
		// sitio de bloqueo mas grande del EmuThread (21,9 % de su tiempo dormido,
		// contra 1,24 % de todas las tomas instrumentadas juntas). Se cronometra
		// con la misma ranura que el resto del camino de interrupciones.
		// LA GANANCIA: con el candado fino activo NO se toma el grueso, asi que
		// este hilo deja de esperar la pasada del worker (2,45 ms) y espera solo
		// las fronteras (microsegundos). Con la valvula apagada se toman los dos
		// y el comportamiento es el de hoy.
		std::optional<stvge::RastreoCandado> rastroVivo;
		std::unique_lock<std::recursive_mutex> candadoGe(stvge::g_mu, std::defer_lock);
		if (stvge::NivelActivo() != 0 && !stvge::DLFinoActivo()) {
			stvge::RastreoCandado rastro(stvge::kCandGe, "GeIntrHandler");
			stvmed::Cronometro c(stvmed::R_CAND_INTERRUPT);
			candadoGe.lock();
			rastroVivo.emplace(stvge::kCandGe, "GeIntrHandler-vivo");
		}
		// Zona de contabilidad de listas: el testigo cuenta entradas y, sobre
		// todo, ENTRADAS CONCURRENTES. Con el candado grueso debe dar 0.
		stvge::CandadoDL testigoDL("GeIntr::run");

		if (ge_pending_cb.empty()) {
			// sceGeBreak(1) got there first.  If interrupts were off, this one had already been raised.
			DEBUG_LOG(Log::sceGe, "Ignoring GE interrupt, nothing pending anymore");
			return false;
		}

		GeInterruptData intrdata = ge_pending_cb.front();
		DisplayList* dl = gpu->getList(intrdata.listid);

		if (dl == NULL) {
			WARN_LOG(Log::sceGe, "Unable to run GE interrupt: list doesn't exist: %d", intrdata.listid);
			return false;
		}

		if (!dl->interruptsEnabled) {
			ERROR_LOG(Log::sceGe, "Unable to run GE interrupt: list has interrupts disabled, should not happen");
			return false;
		}

		// STV_AVISO_v1: la llamada adelantada. Nada de contabilidad: la lista sigue corriendo.
		if (g_avisoEnCurso == intrdata.listid) {
			SubIntrHandler *h = get(dl->subIntrBase | PSP_GE_SUBINTR_FINISH);
			if (h == NULL) {
				g_avisoEnCurso = -1;
				ge_pending_cb.pop_front();
				return false;
			}
			const StvAvisada &a = g_avisada[intrdata.listid & 63];
			currentMIPS->pc = h->handlerAddress;
			currentMIPS->r[MIPS_REG_A0] = a.token;
			currentMIPS->r[MIPS_REG_A1] = h->handlerArg;
			currentMIPS->r[MIPS_REG_A2] = sceKernelGetCompiledSdkVersion() <= 0x02000010 ? 0 : a.pc + 4;
			return true;
		}

		gpu->InterruptStart(intrdata.listid);

		const u32 cmd = intrdata.cmd;
		bool yaAvisada = false;
		if (cmd == GE_CMD_FINISH && dl->signal == PSP_GE_SIGNAL_NONE) {
			StvAvisada &a = g_avisada[intrdata.listid & 63];
			yaAvisada = a.si;
			if (a.si) {
				a.si = false;
				if (a.token != dl->subIntrToken)
					g_avisoFallos++;
			}
			if (g_avisoPrev.size() > 256)
				g_avisoPrev.clear();
			g_avisoPrev[dl->startpc] = StvAvisoPrev{ dl->subIntrToken, intrdata.pc };
		}
		int subintr = -1;
		if (dl->subIntrBase >= 0) {
			switch (dl->signal) {
			case PSP_GE_SIGNAL_SYNC:
			case PSP_GE_SIGNAL_JUMP:
			case PSP_GE_SIGNAL_CALL:
			case PSP_GE_SIGNAL_RET:
				// Do nothing.
				break;

			case PSP_GE_SIGNAL_HANDLER_PAUSE:
				if (cmd == GE_CMD_FINISH)
					subintr = dl->subIntrBase | PSP_GE_SUBINTR_SIGNAL;
				break;

			default:
				if (cmd == GE_CMD_SIGNAL)
					subintr = dl->subIntrBase | PSP_GE_SUBINTR_SIGNAL;
				else
					subintr = dl->subIntrBase | PSP_GE_SUBINTR_FINISH;
				break;
			}
		}

		// Set the list as complete once the interrupt starts.
		// In other words, not before another interrupt finishes.
		// A list that sceGeBreak(1) reset in the meantime stays that way.
		if (dl->signal != PSP_GE_SIGNAL_HANDLER_PAUSE && cmd == GE_CMD_FINISH && dl->state != PSP_GE_DL_STATE_NONE) {
			dl->state = PSP_GE_DL_STATE_COMPLETED;
		}

		// The pause has been delivered now. It's marked the same way as sceGeBreak does, which
		// is what lets sceGeContinue through again.
		if (dl->signal == PSP_GE_SIGNAL_HANDLER_PAUSE && cmd == GE_CMD_FINISH) {
			dl->signal = PSP_GE_SIGNAL_HANDLER_SUSPEND;
		}

		SubIntrHandler* handler = yaAvisada ? nullptr : get(subintr);
		if (handler != NULL) {
			// The callback may read the depth buffer on the CPU (light flares in Syphon Filter, Wipeout Pure
			// and Resistance: Retribution), and on hardware the drawing is done by now.
			if (!PSP_CoreParameter().compat.flags().DepthRasterNoCallbackWait) {
				gpu->WaitForSubmittedDepth();
			}
			DEBUG_LOG(Log::CPU, "Entering GE interrupt handler %08x", handler->handlerAddress);
			currentMIPS->pc = handler->handlerAddress;
			u32 data = dl->subIntrToken;
			currentMIPS->r[MIPS_REG_A0] = data & 0xFFFF;
			currentMIPS->r[MIPS_REG_A1] = handler->handlerArg;
			currentMIPS->r[MIPS_REG_A2] = sceKernelGetCompiledSdkVersion() <= 0x02000010 ? 0 : intrdata.pc + 4;
			// RA is already taken care of in __RunOnePendingInterrupt
			return true;
		}

		if (dl->signal == PSP_GE_SIGNAL_HANDLER_SUSPEND && cmd == GE_CMD_SIGNAL) {
			if (sceKernelGetCompiledSdkVersion() <= 0x02000010) {
				if (dl->state != PSP_GE_DL_STATE_NONE && dl->state != PSP_GE_DL_STATE_COMPLETED) {
					dl->state = PSP_GE_DL_STATE_QUEUED;
				}
			}
		}

		ge_pending_cb.pop_front();
		// EL CUARTO CICLO, cazado por el rastreador de orden de candados:
		// InterruptEnd puede necesitar el candado GRUESO (su rama rara), y este
		// manejador ya tiene el FINO tomado -> g_muDL -> g_mu, contra el
		// g_mu -> g_muDL del worker. Se suelta el fino ANTES de llamarla: la
		// contabilidad de esta funcion ya esta hecha a esta altura, y
		// InterruptEnd toma por su cuenta lo que necesite, en el orden correcto.
		testigoDL.soltar();
		gpu->InterruptEnd(intrdata.listid);
		// Seen in GoW.
		if (subintr >= 0) {
			DEBUG_LOG(Log::sceGe, "Ignoring interrupt for display list %d, already been released.", intrdata.listid);
		}

		// The GE debugger is stopped in a list. The queue carries on from there when stepping resumes,
		// and running it here would continue that list from the wrong place.
		if (gpu->IsStoppedAtDebugBreak()) {
			return false;
		}
		// STV_GE_THREAD_v1: sin split (aca no hay syscall que partir). Los candados se sueltan ANTES: el despacho puede
		// esperar al worker.
		testigoDL.soltar();       // el fino se suelta acá SIEMPRE
		if (candadoGe.owns_lock()) {
			candadoGe.unlock();   // el grueso, solo si se llego a tomar
		}
		StvGeDespacharCola(false);
		return false;
	}

	void handleResult(PendingInterrupt& pend) override {
		// Only from a broken savestate: the interrupt was running, but nothing is pending.
		if (ge_pending_cb.empty()) {
			ERROR_LOG(Log::sceGe, "GE interrupt finished with nothing pending");
			return;
		}
		// STV_GE_THREAD_v1: mismo esquema que run() — candado sobre el estado,
		// soltado antes del despacho final.
		// LA GANANCIA: con el candado fino activo NO se toma el grueso, asi que
		// este hilo deja de esperar la pasada del worker (2,45 ms) y espera solo
		// las fronteras (microsegundos). Con la valvula apagada se toman los dos
		// y el comportamiento es el de hoy.
		std::optional<stvge::RastreoCandado> rastroVivo;
		std::unique_lock<std::recursive_mutex> candadoGe(stvge::g_mu, std::defer_lock);
		if (stvge::NivelActivo() != 0 && !stvge::DLFinoActivo()) {
			stvmed::Cronometro c(stvmed::R_CAND_INTERRUPT);   // STV_MEDIDOR: ver run()
			candadoGe.lock();
		}
		stvge::CandadoDL testigoDL("GeIntr::handleResult");   // ver run()

		GeInterruptData intrdata = ge_pending_cb.front();
		ge_pending_cb.pop_front();
		if (g_avisoEnCurso == intrdata.listid) {   // STV_AVISO_v1
			g_avisoEnCurso = -1;
			return;
		}
		if (!gpu->IsValidListId(intrdata.listid)) {
			ERROR_LOG(Log::sceGe, "GE interrupt finished for invalid list %d", intrdata.listid);
			return;
		}

		DisplayList* dl = gpu->getList(intrdata.listid);
		if (!dl->interruptsEnabled) {
			ERROR_LOG(Log::sceGe, "Unable to finish GE interrupt: list has interrupts disabled, should not happen");
			return;
		}

		switch (intrdata.cmd == GE_CMD_SIGNAL ? dl->signal : PSP_GE_SIGNAL_NONE) {
		case PSP_GE_SIGNAL_HANDLER_SUSPEND:
			if (sceKernelGetCompiledSdkVersion() <= 0x02000010) {
				// uofw says dl->state = endCmd & 0xFF;
				DisplayListState newState = static_cast<DisplayListState>(Memory::IsValid4AlignedAddress(intrdata.pc - 4) ? Memory::ReadUnchecked_U32(intrdata.pc - 4) & 0xFF : 0);
				//dl->status = static_cast<DisplayListStatus>(Memory::ReadUnchecked_U32(intrdata.pc) & 0xFF);
				//if(dl->status < 0 || dl->status > PSP_GE_LIST_PAUSED)
				//	ERROR_LOG(Log::sceGe, "Weird DL status after signal suspend %x", dl->status);
				if (newState != PSP_GE_DL_STATE_RUNNING) {
					DEBUG_LOG(Log::sceGe, "GE Interrupt: newState might be %d", newState);
				}

				if (dl->state != PSP_GE_DL_STATE_NONE && dl->state != PSP_GE_DL_STATE_COMPLETED) {
					dl->state = PSP_GE_DL_STATE_QUEUED;
				}
			}
			break;
		default:
			break;
		}

		// EL CUARTO CICLO, cazado por el rastreador de orden de candados:
		// InterruptEnd puede necesitar el candado GRUESO (su rama rara), y este
		// manejador ya tiene el FINO tomado -> g_muDL -> g_mu, contra el
		// g_mu -> g_muDL del worker. Se suelta el fino ANTES de llamarla: la
		// contabilidad de esta funcion ya esta hecha a esta altura, y
		// InterruptEnd toma por su cuenta lo que necesite, en el orden correcto.
		testigoDL.soltar();
		gpu->InterruptEnd(intrdata.listid);

		// TODO: This is called from __KernelReturnFromInterrupt which does a bunch of stuff afterwards.
		// Using hleSplitSyscallOverGe here breaks the gpu/signals/suspend.prx test, for that reason.
		// However, it's still useful when debugging, and I believe the scheduling difference is quite insignificant -
		// we are already being extremely inaccurate by blasting the full display list here instead of running
		// it in the background in parallel with the CPU.
		// So, when debugging is active, we'll just use hleSplitSyscallOverGe.
		// LLAVES OBLIGATORIAS. Sin ellas el if cubria SOLO la primera linea y el
		// unlock corria siempre: con la valvula encendida el grueso nunca se
		// toma, asi que era un unlock sobre un candado no poseido ->
		// std::system_error y el proceso muerto. Lo metio una edicion
		// automatica mia y la sangria lo disimulaba.
		testigoDL.soltar();       // el fino se suelta acá SIEMPRE
		if (candadoGe.owns_lock()) {
			candadoGe.unlock();   // el grueso, solo si se llego a tomar
		}
		StvGeDespacharCola(true);  // STV_GE_THREAD_v1
	}
};

static void __GeExecuteSync(u64 userdata, int cyclesLate) {
	int listid = userdata >> 32;
	GPUSyncType type = (GPUSyncType) (userdata & 0xFFFFFFFF);
	bool wokeThreads = __GeTriggerWait(type, listid);
	gpu->SyncEnd(type, listid, wokeThreads);
}

static void __GeExecuteInterrupt(u64 userdata, int cyclesLate) {
	__TriggerInterrupt(PSP_INTR_IMMEDIATE, PSP_GE_INTR, PSP_INTR_SUB_NONE);
}

static void __GeCheckCycles(u64 userdata, int cyclesLate) {
	// Deprecated
}

void __GeInit() {
	memset(&ge_used_callbacks, 0, sizeof(ge_used_callbacks));
	memset(&ge_callback_data, 0, sizeof(ge_callback_data));
	ge_pending_cb.clear();
	StvAvisoLimpiar();
	g_avisoPrev.clear();
	__RegisterIntrHandler(PSP_GE_INTR, new GeIntrHandler());

	geSyncEvent = CoreTiming::RegisterEvent("GeSyncEvent", &__GeExecuteSync);
	geInterruptEvent = CoreTiming::RegisterEvent("GeInterruptEvent", &__GeExecuteInterrupt);

	// Deprecated
	geCycleEvent = CoreTiming::RegisterEvent("GeCycleEvent", &__GeCheckCycles);

	listWaitingThreads.clear();
	drawWaitingThreads.clear();
}

struct GeInterruptData_v1 {
	int listid;
	u32 pc;
};

void __GeDoState(PointerWrap &p) {
	auto s = p.Section("sceGe", 1, 2);
	if (!s)
		return;

	DoArray(p, ge_callback_data, ARRAY_SIZE(ge_callback_data));
	DoArray(p, ge_used_callbacks, ARRAY_SIZE(ge_used_callbacks));

	if (s >= 2) {
		Do(p, ge_pending_cb);
	} else {
		std::list<GeInterruptData_v1> old;
		Do(p, old);
		ge_pending_cb.clear();
		for (const auto &ge : old) {
			GeInterruptData intrdata = {ge.listid, ge.pc};
			intrdata.cmd = Memory::IsValid4AlignedAddress(ge.pc - 4) ? Memory::ReadUnchecked_U32(ge.pc - 4) >> 24 : 0;
			ge_pending_cb.push_back(intrdata);
		}
	}
	if (p.mode == p.MODE_READ) {
		StvAvisoLimpiar();
		for (const auto &intrdata : ge_pending_cb) {
			if (!gpu->IsValidListId(intrdata.listid)) {
				ERROR_LOG(Log::sceGe, "Savestate failure: invalid pending GE interrupt list id %d", intrdata.listid);
				p.SetError(p.ERROR_FAILURE);
				ge_pending_cb.clear();
				return;
			}
		}
	}

	Do(p, geSyncEvent);
	CoreTiming::RestoreRegisterEvent(geSyncEvent, "GeSyncEvent", &__GeExecuteSync);
	Do(p, geInterruptEvent);
	CoreTiming::RestoreRegisterEvent(geInterruptEvent, "GeInterruptEvent", &__GeExecuteInterrupt);
	Do(p, geCycleEvent);
	CoreTiming::RestoreRegisterEvent(geCycleEvent, "GeCycleEvent", &__GeCheckCycles);

	Do(p, listWaitingThreads);
	Do(p, drawWaitingThreads);

	// Everything else is done in sceDisplay.
}

void __GeShutdown() {
}

bool __GeTriggerSync(GPUSyncType type, int id, u64 atTicks) {
	// STV_GE_THREAD_v1: en el worker no se toca CoreTiming (no es thread-safe
	// y es territorio del EmuThread). Se postea el descriptor con los MISMOS
	// argumentos y el drenaje ejecuta este mismo cuerpo en el EmuThread. El
	// true replica el retorno del camino inline (nadie lo consume aca).
	if (stvge::EnWorker()) {
		stvge::PostearSync(type, id, atTicks);
		return true;
	}
	u64 userdata = (u64)id << 32 | (u64)type;
	s64 future = atTicks - CoreTiming::GetTicks(currentMIPS);
	if (type == GPU_SYNC_DRAW) {
		s64 left = CoreTiming::UnscheduleEvent(geSyncEvent, userdata);
		if (left > future)
			future = left;
	}
	CoreTiming::ScheduleEvent(future, geSyncEvent, userdata);
	return true;
}

void __GeCancelRaisedInterrupts(bool interruptRunning) {
	StvAvisoLimpiar();
	int count = __CancelRaisedInterrupts(PSP_GE_INTR);
	// They're raised in the order they were triggered. Hence these are the oldest ones - after the one
	// being handled right now (if any) which is still needed when its handler returns.
	auto it = ge_pending_cb.begin();
	if (interruptRunning && it != ge_pending_cb.end())
		++it;
	for (; count > 0 && it != ge_pending_cb.end(); --count) {
		DisplayList *dl = gpu->getList(it->listid);
		if (dl)
			dl->pendingInterrupt = false;
		it = ge_pending_cb.erase(it);
	}
}

bool __GeTriggerInterrupt(int listid, u32 pc, u64 atTicks) {
	stvge::CandadoDL zonaDL("__GeTriggerInterrupt");   // contabilidad de listas
	// STV_GE_THREAD_v1: idem __GeTriggerSync. En v1.20.4 esta funcion devuelve
	// true INCONDICIONALMENTE (verificado: no hay camino que devuelva false),
	// asi que Execute_End puede tomar su rama pendingInterrupt en el worker
	// sin esperar al drenaje: la decision no depende del kernel. Nota: el cmd
	// se lee de memoria emulada (pc - 4) recien al drenar; un juego que
	// reescriba su lista bajo una interrupcion pendiente veria la palabra
	// nueva, igual que en la PSP real donde la interrupcion tambien llega
	// despues de ejecutada la lista.
	if (stvge::EnWorker()) {
		const StvAvisada &a = g_avisada[listid & 63];   // STV_AVISO_v1, con g_muDL
		if (a.si)
			StvAvisoComparar(a);
		stvge::PostearInterrupt(listid, pc, atTicks);
		return true;
	}
	GeInterruptData intrdata;
	intrdata.listid = listid;
	intrdata.pc = pc;
	intrdata.cmd = Memory::ReadUnchecked_U32(pc - 4) >> 24;

	ge_pending_cb.push_back(intrdata);

	u64 userdata = (u64)listid << 32 | (u64) pc;
	CoreTiming::ScheduleEvent(atTicks - CoreTiming::GetTicks(currentMIPS), geInterruptEvent, userdata);
	return true;
}

// STV_GE_OCIO_v1: hay algun hilo emulado dormido en sceGeDrawSync/sceGeListSync
// esperando una terminacion. Solo EmuThread (las listas las tocan el wait y
// __GeTriggerSync, que en modo worker se drena en el EmuThread).
bool __GeHayHilosEsperando() {
	if (!drawWaitingThreads.empty())
		return true;
	for (const auto &kv : listWaitingThreads) {
		if (!kv.second.empty())
			return true;
	}
	return false;
}

// STV_AVISO_v1. Solo EmuThread, desde el ocio y con el hilo del GE corriendo una lista. true = hay un aviso agendado para ya.
bool __GeAdelantarAviso() {
	static u32 llamadas = 0;
#if PPSSPP_PLATFORM(ANDROID)
	if (++llamadas % 600 == 0)
		__android_log_print(ANDROID_LOG_INFO, "STV", "STV: avisos adelantados %u de %u dato_errado=%u pisadas=%u sin_dato=%u falta=%u B (STV_AVISO_v1, debug.stv.ge.aviso)", g_avisoN, llamadas, g_avisoFallos, g_avisoPisadas, g_avisoSinDato, (u32)(g_avisoFalta / std::max(1u, g_avisoN)));
#endif
	stvge::CandadoDL zonaDL("__GeAdelantarAviso");
	if (g_avisoEnCurso >= 0 || !ge_pending_cb.empty() || stvge::HayTerminaciones())
		return false;
	const DisplayList *dl = gpu->StvListaActual();
	if (!dl || dl->state != PSP_GE_DL_STATE_RUNNING || dl->pendingInterrupt || !dl->interruptsEnabled || dl->stall != 0 ||
		dl->signal != PSP_GE_SIGNAL_NONE || dl->subIntrBase < 0 || dl->id >= 64 || g_avisada[dl->id].si)
		return false;
	auto it = g_avisoPrev.find(dl->startpc);
	if (it == g_avisoPrev.end()) {
		g_avisoSinDato++;
		return false;
	}
	g_avisada[dl->id] = StvAvisada{ true, it->second.token, it->second.pc, dl->pc, StvAvisoHash(dl->pc, it->second.pc) };
	g_avisoFalta += it->second.pc > dl->pc ? it->second.pc - dl->pc : 0;
	g_avisoEnCurso = dl->id;
	StvAvisoFoto(dl->startpc, it->second.pc, dl->pc);
	GeInterruptData intrdata;
	intrdata.listid = dl->id;
	intrdata.pc = it->second.pc;
	intrdata.cmd = GE_CMD_FINISH;
	ge_pending_cb.push_back(intrdata);
	CoreTiming::ScheduleEvent(0, geInterruptEvent, (u64)dl->id << 32 | (u64)it->second.pc);
	g_avisoN++;
	return true;
}

void __GeWaitCurrentThread(GPUSyncType type, SceUID waitId, const char *reason) {
	WaitType waitType;
	if (type == GPU_SYNC_DRAW) {
		drawWaitingThreads.push_back(__KernelGetCurThread());
		waitType = WAITTYPE_GEDRAWSYNC;
	} else if (type == GPU_SYNC_LIST) {
		listWaitingThreads[waitId].push_back(__KernelGetCurThread());
		waitType = WAITTYPE_GELISTSYNC;
	} else {
		ERROR_LOG(Log::sceGe, "__GeWaitCurrentThread: bad wait type");
		return;
	}

	__KernelWaitCurThread(waitType, waitId, 0, 0, false, reason);
}

static bool __GeTriggerWait(WaitType waitType, SceUID waitId, WaitingThreadList &waitingThreads) {
	// TODO: Do they ever get a result other than 0?
	bool wokeThreads = false;
	for (int threadID : waitingThreads)
		wokeThreads |= HLEKernel::ResumeFromWait(threadID, waitType, waitId, 0);
	waitingThreads.clear();
	gstate_c.textureSyncTimeDomain++;
	gpuStats.perFrame.numGEInterrupts++;
	return wokeThreads;
}

bool __GeTriggerWait(GPUSyncType type, SceUID waitId) {
	// We check for the old type for old savestate compatibility.
	if (type == GPU_SYNC_DRAW || (WaitType)type == WAITTYPE_GEDRAWSYNC)
		return __GeTriggerWait(WAITTYPE_GEDRAWSYNC, waitId, drawWaitingThreads);
	else if (type == GPU_SYNC_LIST || (WaitType)type == WAITTYPE_GELISTSYNC)
		return __GeTriggerWait(WAITTYPE_GELISTSYNC, waitId, listWaitingThreads[waitId]);
	else
		ERROR_LOG(Log::sceGe, "__GeTriggerWait: bad wait type");
	return false;
}

// Some games spam this, like MediEvil.
static u32 sceGeEdramGetAddr() {
	u32 retVal = 0x04000000;
	hleEatCycles(150);
	return hleLogVerbose(Log::sceGe, retVal);
}

// TODO: Return a different value for the PS3 enhanced-emulator games?
static u32 sceGeEdramGetSize() {
	const u32 retVal = 0x00200000;
	return hleLogVerbose(Log::sceGe, retVal);
}

// The calls a PSP-2000 and later switch to their 4MB of VRAM with. We have the PSP-1000's 2MB, and
// answer as it does (gpu/ge/kernel/edramsize).
static u32 sceGeEdramGetHwSize() {
	return hleLogDebug(Log::sceGe, 0x00200000);
}

static int sceGeEdramSetSize(u32 size) {
	if (size != 0x00200000)
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_INVALID_SIZE);
	return hleLogDebug(Log::sceGe, 0);
}

static int __GeSubIntrBase(int callbackId) {
	return callbackId * 2;
}

u32 sceGeListEnQueue(MIPSState *mips, u32 listAddress, u32 stallAddress, int callbackId, u32 optParamAddr) {
	auto optParam = PSPPointer<PspGeListArgs>::Create(optParamAddr);

	bool runList;
	u32 listID = gpu->EnqueueList(listAddress, stallAddress, __GeSubIntrBase(callbackId), optParam, false, &runList);
	if ((int)listID >= 0)
		listID = LIST_ID_MAGIC ^ listID;
	if (runList) {
		StvGeDespacharCola(true);  // STV_GE_THREAD_v1
	}
	hleEatCycles(490);
	hleCoreTimingForceCheck();
	DEBUG_LOG(Log::sceGe,
		"%08x=sceGeListEnQueue(addr=%08x, stall=%08x, cbid=%08x, param=%08x) ticks=%lld", listID,
		listAddress, stallAddress, callbackId, optParamAddr, (long long)CoreTiming::GetTicks(mips));
	return hleNoLog(listID); // We already logged above, logs get confusing if we use hleLogSuccess.
}

u32 sceGeListEnQueueHead(MIPSState *mips, u32 listAddress, u32 stallAddress, int callbackId, u32 optParamAddr) {
	DEBUG_LOG(Log::sceGe,
		"sceGeListEnQueueHead(addr=%08x, stall=%08x, cbid=%08x, param=%08x) ticks=%lld",
		listAddress, stallAddress, callbackId, optParamAddr, (long long)CoreTiming::GetTicks(mips));
	auto optParam = PSPPointer<PspGeListArgs>::Create(optParamAddr);

	bool runList;
	u32 listID = gpu->EnqueueList(listAddress, stallAddress, __GeSubIntrBase(callbackId), optParam, true, &runList);
	if ((int)listID >= 0)
		listID = LIST_ID_MAGIC ^ listID;
	if (runList) {
		StvGeDespacharCola(true);  // STV_GE_THREAD_v1
	}
	hleEatCycles(480);
	hleCoreTimingForceCheck();
	return hleNoLog(listID); // We already logged above, logs get confusing if we use hleLogSuccess.
}

static int sceGeListDeQueue(u32 listID) {
	WARN_LOG(Log::sceGe, "sceGeListDeQueue(%08x)", listID);
	int result = gpu->DequeueList(LIST_ID_MAGIC ^ listID);
	hleReSchedule("dlist dequeued");
	return hleNoLog(result);
}

static int sceGeListUpdateStallAddr(u32 displayListID, u32 stallAddress) {
	// Advance() might cause an interrupt, so defer the Advance but do it ASAP.
	// Final Fantasy Type-0 has a graphical artifact without this (timing issue.)
	hleEatCycles(190);
	hleCoreTimingForceCheck();

	DEBUG_LOG(Log::sceGe, "sceGeListUpdateStallAddr(dlid=%i, stalladdr=%08x)", displayListID, stallAddress);
	bool runList;
	int retval = gpu->UpdateStall(LIST_ID_MAGIC ^ displayListID, stallAddress, &runList);
	if (runList) {
		StvGeDespacharCola(true);  // STV_GE_THREAD_v1
	}
	return hleNoLog(retval);
}

// 0 : wait for completion. 1:check and return
int sceGeListSync(u32 displayListID, u32 mode) {
	hleEatCycles(220);  // Fudged without measuring, copying sceGeContinue.
	gstate_c.textureSyncTimeDomain++;
	return hleLogDebug(Log::sceGe, gpu->ListSync(LIST_ID_MAGIC ^ displayListID, mode));
}

static u32 sceGeDrawSync(u32 mode) {
	//wait/check entire drawing state
	if (PSP_CoreParameter().compat.flags().DrawSyncEatCycles)
		hleEatCycles(500000); //HACK(?) : Potential fix for Crash Tag Team Racing and a few Gundam games
	else if (!PSP_CoreParameter().compat.flags().DrawSyncInstant)
		hleEatCycles(1240);
	gstate_c.textureSyncTimeDomain++;
	u32 result = gpu->DrawSync(mode);
	if (mode == 0 && PSP_CoreParameter().compat.flags().ColorPickingDrawSyncReadback) {
		// The game waits for its picking pass here and then reads it from VRAM. It renders to one
		// of two buffers, so read back the one the last list drew to.
		const u32 fb = 0x04000000 | gstate.getFrameBufRawAddress();
		if (fb == 0x04000000 || fb == 0x04080000) {
			gpu->PerformReadbackToMemory(fb, 0x00044000);
		}
	}
	return hleLogDebug(Log::sceGe, result);
}

static int sceGeContinue() {
	bool runList;
	int ret = gpu->Continue(&runList);
	if (runList) {
		StvGeDespacharCola(true);  // STV_GE_THREAD_v1
	}
	hleEatCycles(220);
	hleReSchedule("ge continue");
	return hleLogDebug(Log::sceGe, ret);
}

static int sceGeBreak(u32 mode, u32 unknownPtr) {
	if (mode > 1) {
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_INVALID_MODE, "invalid mode");
	}
	// Not sure what this is supposed to be for...
	if ((int)unknownPtr < 0 || (int)(unknownPtr + 16) < 0) {
		WARN_LOG(Log::sceGe, "sceGeBreak(mode=%d, unknown=%08x): invalid ptr", mode, unknownPtr);
		return SCE_KERNEL_ERROR_PRIV_REQUIRED;
	} else if (unknownPtr != 0) {
		WARN_LOG_ONCE(gebreak_unkptr, Log::sceGe, "sceGeBreak(mode=%d, unknown=%08x): unknown ptr (%s)", mode, unknownPtr, Memory::IsValidAddress(unknownPtr) ? "valid" : "invalid");
	}

	//mode => 0 : current dlist 1: all drawing
	DEBUG_LOG(Log::sceGe, "sceGeBreak(mode=%d, unknown=%08x)", mode, unknownPtr);
	int result = gpu->Break(mode);
	if (result >= 0 && mode == 0) {
		return hleNoLog(LIST_ID_MAGIC ^ result);
	}
	return hleNoLog(result);
}

static u32 sceGeSetCallback(u32 structAddr) {
	int cbID = -1;
	for (size_t i = 0; i < ARRAY_SIZE(ge_used_callbacks); ++i) {
		if (!ge_used_callbacks[i]) {
			cbID = (int) i;
			break;
		}
	}

	if (cbID == -1) {
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_OUT_OF_MEMORY, "out of callback ids");
	}

	ge_used_callbacks[cbID] = true;
	auto callbackData = PSPPointer<PspGeCallbackData>::Create(structAddr);
	ge_callback_data[cbID] = *callbackData;
	callbackData.NotifyRead("GeSetCallback");

	int subIntrBase = __GeSubIntrBase(cbID);

	// TODO: Maybe don't ignore return values of the hleCalls?

	if (ge_callback_data[cbID].finish_func != 0) {
		hleCall(InterruptManager, u32, sceKernelRegisterSubIntrHandler, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_FINISH,
				ge_callback_data[cbID].finish_func, ge_callback_data[cbID].finish_arg);
		hleCall(InterruptManager, u32, sceKernelEnableSubIntr, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_FINISH);
	}
	if (ge_callback_data[cbID].signal_func != 0) {
		hleCall(InterruptManager, u32, sceKernelRegisterSubIntrHandler, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_SIGNAL,
				ge_callback_data[cbID].signal_func, ge_callback_data[cbID].signal_arg);
		hleCall(InterruptManager, u32, sceKernelEnableSubIntr, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_SIGNAL);
	}

	return hleLogDebug(Log::sceGe, cbID);
}

static int sceGeUnsetCallback(u32 cbID) {
	if (cbID >= ARRAY_SIZE(ge_used_callbacks)) {
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_INVALID_ID, "invalid callback id");
	}

	if (ge_used_callbacks[cbID]) {
		int subIntrBase = __GeSubIntrBase(cbID);

		// TODO: Maybe don't ignore return values?
		hleCall(InterruptManager, u32, sceKernelReleaseSubIntrHandler, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_FINISH);
		hleCall(InterruptManager, u32, sceKernelReleaseSubIntrHandler, PSP_GE_INTR, subIntrBase | PSP_GE_SUBINTR_SIGNAL);
	} else {
		WARN_LOG(Log::sceGe, "sceGeUnsetCallback(cbid=%08x): ignoring unregistered callback id", cbID);
	}

	ge_used_callbacks[cbID] = false;
	return hleLogDebug(Log::sceGe, 0);
}

// Points to 512 32-bit words, where we can probably layout the context however we want
// unless some insane game pokes it and relies on it...
u32 sceGeSaveContext(u32 ctxAddr) {
	// STV_GE_THREAD_v1: BusyDrawing toma el candado del GE adentro. Si vuelve
	// false, la cola quedo vacia CON el candado tomado, o sea el worker
	// termino su pasada y no puede arrancar otra sin que ESTE hilo lo
	// despierte: el gstate.Save de abajo no necesita candado propio.
	if (gpu->BusyDrawing()) {
		// Real error code.
		return hleLogWarning(Log::sceGe, -1, "lists in process, aborting");
	}

	// Let's just dump gstate.
	// A context (SceGeContext) is 512 words.
	if (Memory::IsValidRange(ctxAddr, 512 * 4)) {
		gstate.Save((u32_le *)Memory::GetPointerOrException(ctxAddr));
	}

	// This action should probably be pushed to the end of the queue of the display thread -
	// when we have one.
	return hleLogDebug(Log::sceGe, 0);
}

u32 sceGeRestoreContext(u32 ctxAddr) {
	// STV_GE_THREAD_v1: mismo razonamiento que sceGeSaveContext — worker
	// probadamente idle tras BusyDrawing()==false; ReapplyGfxState ademas
	// toma el candado por su cuenta.
	if (gpu->BusyDrawing()) {
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_BUSY, "lists in process, aborting");
	}

	if (Memory::IsValidRange(ctxAddr, 512 * 4)) {
		gstate.Restore((u32_le *)Memory::GetPointerOrException(ctxAddr));
	}

	gpu->ReapplyGfxState();
	return hleLogDebug(Log::sceGe, 0);
}

static int sceGeGetMtx(int type, u32 matrixPtr) {
	int size = type == GE_MTX_PROJECTION ? 16 : 12;
	if (!Memory::IsValidRange(matrixPtr, size * sizeof(float))) {
		return hleLogError(Log::sceGe, -1, "bad matrix ptr");
	}

	u32_le *dest = (u32_le *)Memory::GetPointerWriteUnchecked(matrixPtr);
	// Note: this reads the CPU-visible matrix values, which may differ from the actual used values.
	// They only differ when more DATA commands are sent than are valid for a matrix.
	if (!gpu || !gpu->GetMatrix24(GEMatrixType(type), dest, 0))
		return hleLogError(Log::sceGe, SCE_KERNEL_ERROR_INVALID_INDEX, "invalid matrix");

	return hleLogDebug(Log::sceGe, 0);
}

static u32 sceGeGetCmd(int cmd) {
	if (cmd >= 0 && cmd < (int)ARRAY_SIZE(gstate.cmdmem)) {
		// Does not mask away the high bits.  But matrix regs don't read back.
		u32 val = gstate.cmdmem[cmd];
		switch (cmd) {
		case GE_CMD_BONEMATRIXDATA:
		case GE_CMD_WORLDMATRIXDATA:
		case GE_CMD_VIEWMATRIXDATA:
		case GE_CMD_PROJMATRIXDATA:
		case GE_CMD_TGENMATRIXDATA:
			val &= 0xFF000000;
			break;

		case GE_CMD_BONEMATRIXNUMBER:
			val &= 0xFF00007F;
			break;

		case GE_CMD_WORLDMATRIXNUMBER:
		case GE_CMD_VIEWMATRIXNUMBER:
		case GE_CMD_PROJMATRIXNUMBER:
		case GE_CMD_TGENMATRIXNUMBER:
			val &= 0xFF00000F;
			break;

		default:
			break;
		}
		return hleLogDebug(Log::sceGe, val);
	}
	return hleLogError(Log::sceGe, SCE_KERNEL_ERROR_INVALID_INDEX);
}

static int sceGeGetStack(int index, u32 stackPtr) {
	return hleLogWarning(Log::sceGe, gpu->GetStack(index, stackPtr));
}

static u32 sceGeEdramSetAddrTranslation(u32 new_size) {
	bool outsideRange = new_size != 0 && (new_size < 0x200 || new_size > 0x1000);
	bool notPowerOfTwo = (new_size & (new_size - 1)) != 0;
	if (outsideRange || notPowerOfTwo) {
		return hleLogWarning(Log::sceGe, SCE_KERNEL_ERROR_INVALID_VALUE, "invalid value");
	}
	if (!gpu) {
		return hleLogError(Log::sceGe, -1, "GPUInterface not available");
	}

	return hleLogDebug(Log::sceGe, gpu->SetAddrTranslation(new_size));
}

const HLEFunction sceGe_user[] = {
	{0XE47E40E4, &WrapU_V<sceGeEdramGetAddr>,            "sceGeEdramGetAddr",            'x', ""    },
	{0XAB49E76A, &WrapU_UUIU<sceGeListEnQueue>,          "sceGeListEnQueue",             'x', "xxip"},
	{0X1C0D95A6, &WrapU_UUIU<sceGeListEnQueueHead>,      "sceGeListEnQueueHead",         'x', "xxip"},
	{0XE0D68148, &WrapI_UU<sceGeListUpdateStallAddr>,    "sceGeListUpdateStallAddr",     'i', "xx"  },
	{0X03444EB4, &WrapI_UU<sceGeListSync>,               "sceGeListSync",                'x', "xx"  },
	{0XB287BD61, &WrapU_U<sceGeDrawSync>,                "sceGeDrawSync",                'x', "x"   },
	{0XB448EC0D, &WrapI_UU<sceGeBreak>,                  "sceGeBreak",                   'i', "xx"  },
	{0X4C06E472, &WrapI_V<sceGeContinue>,                "sceGeContinue",                'i', ""    },
	{0XA4FC06A4, &WrapU_U<sceGeSetCallback>,             "sceGeSetCallback",             'i', "p"   },
	{0X05DB22CE, &WrapI_U<sceGeUnsetCallback>,           "sceGeUnsetCallback",           'i', "x"   },
	{0X1F6752AD, &WrapU_V<sceGeEdramGetSize>,            "sceGeEdramGetSize",            'x', ""    },
	{0XB77905EA, &WrapU_U<sceGeEdramSetAddrTranslation>, "sceGeEdramSetAddrTranslation", 'x', "x"   },
	{0XDC93CFEF, &WrapU_I<sceGeGetCmd>,                  "sceGeGetCmd",                  'x', "i"   },
	{0X57C8945B, &WrapI_IU<sceGeGetMtx>,                 "sceGeGetMtx",                  'i', "ip"  },
	{0X438A385A, &WrapU_U<sceGeSaveContext>,             "sceGeSaveContext",             'x', "x"   },
	{0X0BF608FB, &WrapU_U<sceGeRestoreContext>,          "sceGeRestoreContext",          'x', "x"   },
	{0X5FB86AB0, &WrapI_U<sceGeListDeQueue>,             "sceGeListDeQueue",             'i', "x"   },
	{0XE66CB92E, &WrapI_IU<sceGeGetStack>,               "sceGeGetStack",                'i', "ix"  },
	// Driver only.
	{0X547EC5F0, &WrapU_V<sceGeEdramGetHwSize>,          "sceGeEdramGetHwSize",          'x', ""    },
	{0XD8633888, &WrapI_U<sceGeEdramSetSize>,            "sceGeEdramSetSize",            'i', "x"   },
};

void Register_sceGe_user() {
	RegisterHLEModule("sceGe_user", ARRAY_SIZE(sceGe_user), sceGe_user);
}

void Register_sceGe_driver() {
	// Same function set as sceGe_user; imported by kernel modules like chfont.prx
	// using the driver NIDs (e.g. 0xE47E40E4 = sceGeEdramGetAddr).
	RegisterHLEModule("sceGe_driver", ARRAY_SIZE(sceGe_user), sceGe_user);
}
