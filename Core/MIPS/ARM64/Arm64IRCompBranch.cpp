// Copyright (c) 2023- PPSSPP Project.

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

#include "ppsspp_config.h"
// In other words, PPSSPP_ARCH(ARM64) || DISASM_ALL.
#if PPSSPP_ARCH(ARM64) || (PPSSPP_PLATFORM(WINDOWS) && !defined(__LIBRETRO__))

#include "Core/MIPS/ARM64/Arm64IRJit.h"
#include "Core/MIPS/ARM64/Arm64IRRegCache.h"

// This file contains compilation for exits.
//
// All functions should have CONDITIONAL_DISABLE, so we can narrow things down to a file quickly.
// Currently known non working ones should have DISABLE.  No flags because that's in IR already.

// #define CONDITIONAL_DISABLE { CompIR_Generic(inst); return; }
#define CONDITIONAL_DISABLE {}
#define DISABLE { CompIR_Generic(inst); return; }
#define INVALIDOP { _assert_msg_(false, "Invalid IR inst %d", (int)inst.op); CompIR_Generic(inst); return; }

namespace MIPSComp {

using namespace Arm64Gen;
using namespace Arm64IRJitConstants;

// STV_RETORNO_v1 (2026-12-26). Every jr ra looked its block up in the block shadow, which is as large as the RAM: a cold line
// each time, 5 % of the EmuThread in Spider-Man 3. Instead, a call writes down (return address, host code to go to) in a
// 64 entry table indexed by the stack pointer, which is the same again when the function returns. The return only
// compares the address, so whatever a game does to its stack or threads, a wrong entry is a miss and never a wrong jump.
// The host code is an exit linked to the return block, so it checks the downcount as any other.
bool Arm64JitBackend::StvEsRetorno(IRReg reg) const {
	for (int i = compilingIndex_ - 1; i >= 0 && i > compilingIndex_ - 8; --i) {
		const IRInst &a = compilingInsts_[i];
		if (a.op == IROp::AndConst && a.dest == reg)
			return a.src1 == MIPS_REG_RA;
	}
	return false;
}

bool Arm64JitBackend::StvDirRetorno(uint32_t *ra) const {
	for (int i = compilingIndex_ - 1; i >= 0 && i > compilingIndex_ - 24; --i) {
		const IRInst &a = compilingInsts_[i];
		if (a.op == IROp::SetConst && a.dest == MIPS_REG_RA) {
			*ra = a.constant;
			return (a.constant & 3) == 0;
		}
		const IRMeta *m = GetIRMeta(a.op);
		if ((m->flags & IRFLAG_EXIT) != 0)
			return false;
		if (a.dest == MIPS_REG_RA && m->types[0] == 'G' && (m->flags & (IRFLAG_SRC3 | IRFLAG_SRC3DST)) == 0)
			return false;
	}
	return false;
}

// After FlushAll. Returns where the ADR is, to be filled in once the address is known.
const u8 *Arm64JitBackend::StvAnotarLlamada(uint32_t ra) {
	const int off = (int)offsetof(MIPSState, stvRetorno);
	UBFX(SCRATCH1, W19, 4, 6);
	ADD(SCRATCH1_64, CTXREG, SCRATCH1_64, ArithOption(SCRATCH1_64, ST_LSL, 4));
	MOVI2R(SCRATCH2, ra);
	STR(INDEX_UNSIGNED, SCRATCH2, SCRATCH1_64, off);
	const u8 *adr = GetCodePtr();
	ADR(SCRATCH2_64, 0);
	STR(INDEX_UNSIGNED, SCRATCH2_64, SCRATCH1_64, off + 8);
	return adr;
}

void Arm64JitBackend::StvCerrarLlamada(const u8 *adr, uint32_t ra) {
	const u8 *vuelta = GetCodePtr();
	ARM64XEmitter e(adr, GetWritablePtrFromCodePtr(adr));
	e.ADR(SCRATCH2_64, (s32)(vuelta - adr));
	WriteConstExit(ra);
}

void Arm64JitBackend::CompIR_Exit(IRInst inst) {
	CONDITIONAL_DISABLE;

	ARM64Reg exitReg = INVALID_REG;
	uint32_t ra = 0;
	bool llamada = false;
	const u8 *adrLlamada = nullptr;
	switch (inst.op) {
	case IROp::ExitToConst:
		FlushAll();
		if (stvRetorno_ && StvDirRetorno(&ra)) {
			const u8 *adr = StvAnotarLlamada(ra);
			WriteConstExit(inst.constant);
			StvCerrarLlamada(adr, ra);
			break;
		}
		WriteConstExit(inst.constant);
		break;

	case IROp::ExitToReg:
		exitReg = regs_.MapGPR(inst.src1);
		FlushAll();
		if (stvRetorno_ && StvEsRetorno(inst.src1)) {
			const int off = (int)offsetof(MIPSState, stvRetorno);
			UBFX(SCRATCH1, W19, 4, 6);
			ADD(SCRATCH1_64, CTXREG, SCRATCH1_64, ArithOption(SCRATCH1_64, ST_LSL, 4));
			LDR(INDEX_UNSIGNED, SCRATCH2, SCRATCH1_64, off);
			LDR(INDEX_UNSIGNED, SCRATCH1_64, SCRATCH1_64, off + 8);
			CMP(SCRATCH2, exitReg);
			FixupBranch no = B(CC_NEQ);
			BR(SCRATCH1_64);
			SetJumpTarget(no);
			MOV(SCRATCH1, exitReg);
			B(stvSalidaPorReg_);
			break;
		}
		llamada = stvRetorno_ && StvDirRetorno(&ra);
		if (llamada)
			adrLlamada = StvAnotarLlamada(ra);
		MOV(SCRATCH1, exitReg);
		// The dispatcher's lookup, here: each of these then has its own indirect branch, which the
		// CPU predicts far better than one shared by every jr. Anything unusual goes the long way.
		MovToPC(SCRATCH1);
		{
			// Out of the downcount, or no block yet: the dispatcher, with the PC stored.
			FixupBranch inTime = TBZ(DOWNCOUNTREG, 31);
			B(hooks_.dispatcher);
			SetJumpTarget(inTime);
			ANDI2R(SCRATCH1, SCRATCH1, Memory::BLOCK_SHADOW_ENTRY_MASK);
			MOVP2R(SCRATCH2_64, mips_->space->blockShadow);
			LDR(SCRATCH1, SCRATCH2_64, SCRATCH1_64);
			FixupBranch found = CBNZ(SCRATCH1);
			B(dispatcherNoCheck_);
			SetJumpTarget(found);
			ADD(SCRATCH1_64, JITBASEREG, SCRATCH1_64);
			BR(SCRATCH1_64);
		}
		if (llamada)
			StvCerrarLlamada(adrLlamada, ra);
		break;

	case IROp::ExitToPC:
		FlushAll();
		B(dispatcherCheckCoreState_);
		break;

	default:
		INVALIDOP;
		break;
	}
}

void Arm64JitBackend::CompIR_ExitIf(IRInst inst) {
	CONDITIONAL_DISABLE;

	ARM64Reg lhs = INVALID_REG;
	ARM64Reg rhs = INVALID_REG;
	FixupBranch fixup;
	switch (inst.op) {
	case IROp::ExitToConstIfEq:
	case IROp::ExitToConstIfNeq:
		if (regs_.IsGPRImm(inst.src1) && regs_.GetGPRImm(inst.src1) == 0) {
			lhs = regs_.MapGPR(inst.src2);
			FlushAll();

			if (inst.op == IROp::ExitToConstIfEq)
				fixup = CBNZ(lhs);
			else if (inst.op == IROp::ExitToConstIfNeq)
				fixup = CBZ(lhs);
			else
				_assert_(false);
		} else if (regs_.IsGPRImm(inst.src2) && regs_.GetGPRImm(inst.src2) == 0) {
			lhs = regs_.MapGPR(inst.src1);
			FlushAll();

			if (inst.op == IROp::ExitToConstIfEq)
				fixup = CBNZ(lhs);
			else if (inst.op == IROp::ExitToConstIfNeq)
				fixup = CBZ(lhs);
			else
				_assert_(false);
		} else {
			regs_.Map(inst);
			lhs = regs_.R(inst.src1);
			rhs = regs_.R(inst.src2);
			FlushAll();

			CMP(lhs, rhs);
			if (inst.op == IROp::ExitToConstIfEq)
				fixup = B(CC_NEQ);
			else if (inst.op == IROp::ExitToConstIfNeq)
				fixup = B(CC_EQ);
			else
				_assert_(false);
		}

		WriteConstExit(inst.constant);
		SetJumpTarget(fixup);
		break;

	case IROp::ExitToConstIfGtZ:
		lhs = regs_.MapGPR(inst.src1);
		FlushAll();
		CMP(lhs, 0);
		fixup = B(CC_LE);
		WriteConstExit(inst.constant);
		SetJumpTarget(fixup);
		break;

	case IROp::ExitToConstIfGeZ:
		// In other words, exit if sign bit is 0.
		lhs = regs_.MapGPR(inst.src1);
		FlushAll();
		fixup = TBNZ(lhs, 31);
		WriteConstExit(inst.constant);
		SetJumpTarget(fixup);
		break;

	case IROp::ExitToConstIfLtZ:
		// In other words, exit if sign bit is 1.
		lhs = regs_.MapGPR(inst.src1);
		FlushAll();
		fixup = TBZ(lhs, 31);
		WriteConstExit(inst.constant);
		SetJumpTarget(fixup);
		break;

	case IROp::ExitToConstIfLeZ:
		lhs = regs_.MapGPR(inst.src1);
		FlushAll();
		CMP(lhs, 0);
		fixup = B(CC_GT);
		WriteConstExit(inst.constant);
		SetJumpTarget(fixup);
		break;

	case IROp::ExitToConstIfFpTrue:
	case IROp::ExitToConstIfFpFalse:
		// Note: not used.
		DISABLE;
		break;

	default:
		INVALIDOP;
		break;
	}
}

} // namespace MIPSComp

#endif
