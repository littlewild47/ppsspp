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

#include "ppsspp_config.h"
#include <functional>

#include "Common/Profiler/Profiler.h"
#include "Common/Math/CrossSIMD.h"
#include "Common/GPU/Vulkan/VulkanRenderManager.h"

#include "Common/Log.h"

#include "GPU/GPUState.h"
#include "GPU/ge_constants.h"

#include "Common/GPU/Vulkan/VulkanContext.h"
#include "Common/GPU/Vulkan/VulkanMemory.h"

#include "GPU/GPUCommon.h"
#include "GPU/Common/SplineCommon.h"
#include "GPU/Common/TransformCommon.h"
#include "GPU/Common/VertexDecoderCommon.h"
#include "GPU/Common/SoftwareTransformCommon.h"
#include "GPU/Common/DrawEngineCommon.h"
#include "GPU/Common/ShaderUniforms.h"
#include "GPU/Vulkan/DrawEngineVulkan.h"
#include "GPU/Vulkan/StvSombraRecorte.h"  // STV_SOMBRA_RECORTE_v1
#include "GPU/Common/GPUStateUtils.h"  // STV_DCLOAD_FIJO_v1
#include "Common/StvProp.h"
#include "Core/System.h"
#include "GPU/Vulkan/TextureCacheVulkan.h"
#include "GPU/Vulkan/ShaderManagerVulkan.h"
#include "GPU/Vulkan/PipelineManagerVulkan.h"
#include "GPU/Vulkan/FramebufferManagerVulkan.h"

using namespace PPSSPP_VK;

enum {
	TRANSFORMED_VERTEX_BUFFER_SIZE = VERTEX_BUFFER_MAX * sizeof(TransformedVertex)
};

DrawEngineVulkan::DrawEngineVulkan(Draw::DrawContext *draw)
	: draw_(draw) {
	decOptions_.expand8BitNormalsToFloat = false;
	cpuCullSupported_ = true;
	cpuLitStreamSupported_ = true;
}

void DrawEngineVulkan::InitDeviceObjects() {
	// All resources we need for PSP drawing. Usually only bindings 0 and 2-4 are populated.

	BindingType bindingTypes[VKRPipelineLayout::MAX_DESC_SET_BINDINGS] = {
		BindingType::COMBINED_IMAGE_SAMPLER,  // main
		BindingType::COMBINED_IMAGE_SAMPLER,  // framebuffer-read
		BindingType::COMBINED_IMAGE_SAMPLER,  // palette
		BindingType::UNIFORM_BUFFER_DYNAMIC_ALL,  // uniforms
		BindingType::UNIFORM_BUFFER_DYNAMIC_VERTEX,  // lights
	};

	VulkanContext *vulkan = (VulkanContext *)draw_->GetNativeObject(Draw::NativeObject::CONTEXT);
	VkDevice device = vulkan->GetDevice();

	VulkanRenderManager *renderManager = (VulkanRenderManager *)draw_->GetNativeObject(Draw::NativeObject::RENDER_MANAGER);
	pipelineLayout_ = renderManager->CreatePipelineLayout(bindingTypes, ARRAY_SIZE(bindingTypes), "drawengine_layout");

	pushUBO_ = (VulkanPushPool *)draw_->GetNativeObject(Draw::NativeObject::PUSH_POOL);
	pushVertex_ = new VulkanPushPool(vulkan, "pushVertex", 4 * 1024 * 1024, 256, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
	pushIndex_ = new VulkanPushPool(vulkan, "pushIndex", 512 * 1024, 64, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);

	VkSamplerCreateInfo samp{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samp.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samp.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
	samp.magFilter = VK_FILTER_LINEAR;
	samp.minFilter = VK_FILTER_LINEAR;
	samp.maxLod = VK_LOD_CLAMP_NONE;  // recommended by best practices, has no effect since we don't use mipmaps.
	VkResult res = vkCreateSampler(device, &samp, nullptr, &samplerSecondaryLinear_);
	samp.magFilter = VK_FILTER_NEAREST;
	samp.minFilter = VK_FILTER_NEAREST;
	res = vkCreateSampler(device, &samp, nullptr, &samplerSecondaryNearest_);
	_dbg_assert_(VK_SUCCESS == res);
	res = vkCreateSampler(device, &samp, nullptr, &nullSampler_);
	_dbg_assert_(VK_SUCCESS == res);

}

DrawEngineVulkan::~DrawEngineVulkan() {
	DestroyDeviceObjects();
}

void DrawEngineVulkan::DestroyDeviceObjects() {
	if (!draw_) {
		// We've already done this from LostDevice.
		return;
	}

	VulkanContext *vulkan = (VulkanContext *)draw_->GetNativeObject(Draw::NativeObject::CONTEXT);
	VulkanRenderManager *renderManager = (VulkanRenderManager *)draw_->GetNativeObject(Draw::NativeObject::RENDER_MANAGER);

	draw_->SetInvalidationCallback(InvalidationCallback());
	invalidationCallbackInstalled_ = false;

	pushUBO_ = nullptr;

	if (pushVertex_) {
		pushVertex_->Destroy();
		delete pushVertex_;
		pushVertex_ = nullptr;
	}
	if (pushIndex_) {
		pushIndex_->Destroy();
		delete pushIndex_;
		pushIndex_ = nullptr;
	}
	zeroCpuLitStream_.Destroy(vulkan);
	zeroCpuLitStream_ = VulkanBuffer();

	if (samplerSecondaryNearest_ != VK_NULL_HANDLE)
		vulkan->Delete().QueueDeleteSampler(samplerSecondaryNearest_);
	if (samplerSecondaryLinear_ != VK_NULL_HANDLE)
		vulkan->Delete().QueueDeleteSampler(samplerSecondaryLinear_);
	if (nullSampler_ != VK_NULL_HANDLE)
		vulkan->Delete().QueueDeleteSampler(nullSampler_);

	renderManager->DestroyPipelineLayout(pipelineLayout_);
}

VkBuffer DrawEngineVulkan::ZeroCpuLitStream(VulkanRenderManager *renderManager) {
	if (!zeroCpuLitStream_.Buffer()) {
		VulkanContext *vulkan = (VulkanContext *)draw_->GetNativeObject(Draw::NativeObject::CONTEXT);
		const VkDeviceSize size = VERTEX_BUFFER_MAX * 8;
		zeroCpuLitStream_.Create(vulkan, "zeroCpuLitStream", size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
		VkCommandBuffer cmdInit = renderManager->GetInitCmd();
		vkCmdFillBuffer(cmdInit, zeroCpuLitStream_.Buffer(), 0, size, 0);
		VkBufferMemoryBarrier barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.buffer = zeroCpuLitStream_.Buffer();
		barrier.size = size;
		vkCmdPipelineBarrier(cmdInit, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
	}
	return zeroCpuLitStream_.Buffer();
}

void DrawEngineVulkan::DeviceLost() {
	DestroyDeviceObjects();
	DirtyAllUBOs();
	// The pipelines and views these point to are gone (BeginFrame resets them too, but a flush could come first).
	lastPipeline_ = nullptr;
	boundDepal_ = VK_NULL_HANDLE;
	boundSecondary_ = VK_NULL_HANDLE;
	draw_ = nullptr;
}

void DrawEngineVulkan::DeviceRestore(Draw::DrawContext *draw) {
	draw_ = draw;
	InitDeviceObjects();
}

static int stvVary = 1;    // STV_VARYINGS_v1
// STV_CAPAS_v1
static int stvCapas = 0, stvCapasMin = 40, stvCapasLog = 0;
static struct { int tramos, hechos, rotos, sinDestino; double area, areaHecha; } stvCapasSt;

void DrawEngineVulkan::BeginFrame() {
	DrawEngineCommon::BeginFrame();
	if (!invalidationCallbackInstalled_) {
		draw_->SetInvalidationCallback(std::bind(&DrawEngineVulkan::Invalidate, this, std::placeholders::_1));
		invalidationCallbackInstalled_ = true;
	}

	// STV_AB_v1: fase del cuadro y pase de marca en la fase B (ver Common/StvProp.h)
	{
		static int faseAnt = -1;
		StvAbFase() = StvPropInt("debug.stv.ab") == 1 ? 1 : 0;
		if (StvAbFase() != faseAnt) {   // el estado cacheado (pipeline, stencil, blend) puede depender de la fase
			faseAnt = StvAbFase();
			gstate_c.Dirty(DIRTY_DEPTHSTENCIL_STATE | DIRTY_BLEND_STATE | DIRTY_FRAGMENTSHADER_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE);
		}
	}
	StvAbGate() = StvPropInt("debug.stv.abgate");
	StvSombra::InicioCuadro();  // STV_SOMBRA_RECORTE_v1
	{	// STV_PARTICULA_v1
		StvParticula::Modo() = StvPropDef("debug.stv.particula", 1);
		stvVary = StvPropDef("debug.stv.vary", 1);
		stvCapas = StvPropDef("debug.stv.capas", -1);  // STV_CAPAS_v1
		if (stvCapas < 0) stvCapas = PSP_CoreParameter().compat.flags().StvCapas ? 1 : 0;
		stvCapasMin = StvPropDef("debug.stv.capasmin", 40);
		stvCapasLog = StvPropInt("debug.stv.capaslog");
		static int nc = 0;
		if (stvCapasLog && ++nc >= 60) {
			const auto &c = stvCapasSt;
			STV_LOG("STVCAPAS modo=%d por cuadro: tramos %.1f, en destino chico %.1f, rotos %.1f, sin destino %.1f; pantallas %.1f, de ellas chicas %.1f", stvCapas,
				c.tramos / 60.0, c.hechos / 60.0, c.rotos / 60.0, c.sinDestino / 60.0, c.area / 60.0, c.areaHecha / 60.0);
			nc = 0;
			stvCapasSt = {};
		}
		static int n = 0;
		StvParticula::Stats &s = StvParticula::St();
		if (++n >= 120) {
			n = 0;
			if (StvParticula::Modo() >= 2)
				STV_LOG("STVPARTICULA: por 120 cuadros draws=%d conCaja=%d tri=%d fuera=%d recortados=%d enteros=%d (raros %d) area UV %.0f%% | sin: caja=%d clamp=%d medida=%d formato=%d | texturas %d de %d",
					s.draws, s.conCaja, s.tri, s.fuera, s.recortados, s.enteros, s.raros, s.uvAntes > 0 ? 100.0 * s.uvDespues / s.uvAntes : 100.0,
					s.motivo[0], s.motivo[1], s.motivo[2], s.motivo[3], s.texSi, s.texTot);
			s = StvParticula::Stats();
		}
	}
	if ((StvAbGate() || StvPropInt("debug.stv.abmarca") == 1) && StvAbFase() == 1 && draw_) {
		static Draw::Framebuffer *stvMarca = nullptr;
		if (!stvMarca) stvMarca = draw_->CreateFramebuffer({ 32, 32, 1, 1, 0, false, "STVMarcaAB" });
		if (stvMarca) {
			draw_->BindFramebufferAsRenderTarget(stvMarca, { Draw::RPAction::CLEAR, Draw::RPAction::CLEAR, Draw::RPAction::CLEAR, 0xFF00FF00 }, "STVMarcaAB");
			draw_->Invalidate(InvalidationFlags::CACHED_RENDER_STATE);
		}
	}

	lastPipeline_ = nullptr;

	// These will be re-bound if needed, let's not let old bindings linger around too long.
	boundDepal_ = VK_NULL_HANDLE;
	boundSecondary_ = VK_NULL_HANDLE;

	// pushUBO is the thin3d push pool, don't need to BeginFrame again.
	pushVertex_->BeginFrame();
	pushIndex_->BeginFrame();

	DirtyAllUBOs();

	AssertEmpty();
}

void DrawEngineVulkan::EndFrame() {
	stats_.pushVertexSpaceUsed = (int)pushVertex_->GetUsedThisFrame();
	stats_.pushIndexSpaceUsed = (int)pushIndex_->GetUsedThisFrame();

	AssertEmpty();
}

void DrawEngineVulkan::DirtyAllUBOs() {
	baseUBOOffset = 0;
	lightUBOOffset = 0;
	boneUBOOffset = 0;
	baseBuf = VK_NULL_HANDLE;
	lightBuf = VK_NULL_HANDLE;
	boneBuf = VK_NULL_HANDLE;
	dirtyUniforms_ = DIRTY_BASE_UNIFORMS | DIRTY_LIGHT_UNIFORMS;
	imageView = VK_NULL_HANDLE;
	sampler = VK_NULL_HANDLE;
	gstate_c.Dirty(DIRTY_TEXTURE_IMAGE);
}

void DrawEngineVulkan::Invalidate(InvalidationCallbackFlags flags) {
	if (flags & InvalidationCallbackFlags::COMMAND_BUFFER_STATE) {
		// Nothing here anymore (removed the "frame descriptor set"
		// If we add back "seldomly-changing" descriptors, we might use this again.
	}
	if (flags & InvalidationCallbackFlags::RENDER_PASS_STATE) {
		framebufferManager_->NotifyNewRenderPass();
		// If have a new render pass, dirty our dynamic state so it gets re-set.
		//
		// Dirty everything that has dynamic state that will need re-recording.
		gstate_c.Dirty(DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_BLEND_STATE | DIRTY_TEXTURE_IMAGE | DIRTY_TEXTURE_PARAMS);
		lastPipeline_ = nullptr;
	}
}

// The inline wrapper in the header checks for numDrawCalls_ == 0
// STV: descripcion compacta del primer draw de un paso de render (instrumento
// del perfil por pase): primitiva, vertices, through/HW y el estado que decide
// si el draw escribe cada pixel sin leer el anterior.
static void StvDescribirPrimerDraw(VulkanRenderManager *rm, int prim, int verts, bool hw) {
	if (!rm->StvPasoSinDraws()) return;
	char b[96];
	snprintf(b, sizeof(b), "p%d v%d %s%s bl%d at%d ct%d cm%06x z%d/%d/%d st%d lo%d",
		prim, verts, hw ? "hw" : "sw", gstate.isModeThrough() ? "T" : "", (int)gstate.isAlphaBlendEnabled(),
		gstate.isAlphaTestEnabled() ? (int)gstate.getAlphaTestFunction() : -1, (int)gstate.isColorTestEnabled(),
		gstate.getColorMask() & 0xFFFFFF, (int)gstate.isDepthTestEnabled(), (int)gstate.isDepthWriteEnabled(), (int)gstate.getDepthTestFunction(),
		gstate.isStencilTestEnabled() ? (int)gstate.getStencilTestFunction() : -1, gstate.isLogicOpEnabled() ? (int)gstate.getLogicOp() : -1);
	rm->StvPrimerDraw(b);
}

// ===== STV_DRAW_NULO_v1 (arco GoS 1:1 STV, 2026-10-02) ============================================
// Un draw cuya mezcla es dst*1 + src*0 (FIX 0xFFFFFF y FIX 0) y que no escribe profundidad ni
// stencil/alfa (con el test de stencil apagado PPSSPP no escribe alfa) no cambia ningun bit: no se
// envia. Ghost of Sparta dibuja uno a pantalla entera leyendo el framebuffer principal (2 % de la GPU).
// debug.stv.nulo=0 lo apaga; respeta STV_AB_v1.
static bool StvDrawNulo() {
	static int modo = -1;
	if (modo < 0) modo = StvPropDef("debug.stv.nulo", 1);
	if (modo < 1 || !StvAbActivo() || gstate.isModeClear()) return false;
	if (!gstate.isAlphaBlendEnabled() || gstate.getBlendEq() != GE_BLENDMODE_MUL_AND_ADD) return false;
	if (gstate.getBlendFuncA() != GE_SRCBLEND_FIXA || gstate.getFixA() != 0) return false;
	if (gstate.getBlendFuncB() != GE_DSTBLEND_FIXB || gstate.getFixB() != 0xFFFFFF) return false;
	if (gstate.isLogicOpEnabled() || gstate.isStencilTestEnabled()) return false;
	if (gstate.isDepthTestEnabled() && gstate.isDepthWriteEnabled()) return false;
	static int n = 0;
	if (modo >= 2 && (++n % 600) == 1) STV_LOG("STVNULO: draw nulo salteado (%d)", n);
	return true;
}

// STV_VARYINGS_v1 (arco CoO, 2026-12-30). En la Mali-G57 un pixel de particula cuesta lo que cuestan sus varyings. En la
// pelea del basilisco el fuego pinta 12-14 pantallas por cuadro y el color especular solo eran 1,7 ms. Sobra cuando
// ninguna luz encendida puede dar brillo: vale cero. debug.stv.vary=0 lo apaga; respeta STV_AB_v1.
// Refutado: uv en 16 bits (peor), color plano (flat cuesta lo mismo).
void DrawEngineVulkan::StvVaryings() {
	bool sinEsp = false;
	if (stvVary && StvAbActivo() && gstate.isLightingEnabled() && !gstate.isModeThrough() && !gstate.isModeClear() && gstate.isUsingSecondaryColor()) {
		const bool colorEnVertice = (lastVType_ & GE_VTYPE_COL_MASK) != 0 && (gstate.materialupdate & 4) != 0;
		sinEsp = true;
		if (colorEnVertice || gstate.getMaterialSpecular() != 0)
			for (int i = 0; i < 4 && sinEsp; i++)
				if (gstate.isLightChanEnabled(i) && gstate.isUsingSpecularLight(i) && gstate.getSpecularColor(i) != 0) sinEsp = false;
	}
	if (sinEsp != gstate_c.stvSinEspecular) {
		gstate_c.stvSinEspecular = sinEsp;
		gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE);
	}
}

// ===== STV_CAPAS_v1 (arco CoO, 2026-12-30) =========================================================
// El fuego y el humo de God of War son decenas de mezclas seguidas, al final de la escena, que pintan 8-14 pantallas por
// cuadro sin escribir profundidad. Un tramo asi se dibuja en un destino mas chico (negro, alfa 1) contra la profundidad
// reducida y se compone de una vez: suma (SRC_ALPHA, ONE) acumula color; humo (SRC_ALPHA, ONE_MINUS_SRC_ALPHA) ademas
// multiplica el alfa por 1-a, y el resultado es color + cuadro * alfa. Los comandos se graban en su lugar y se mudan
// recien al terminar el tramo: si algo cierra el pase antes, queda como siempre.
// debug.stv.capas: sin poner = la lista StvCapas del compat.ini; 0 apagado, 1 = resolucion de la PSP, 10-94 = % de la del cuadro. debug.stv.capasmin: decimas de
// pantalla que tiene que pintar el tramo para que valga el corte. debug.stv.capaslog=1: cuenta.

bool DrawEngineVulkan::StvCapaCandidato(GEPrimitiveType prim) const {
	if (prim != GE_PRIM_TRIANGLES && prim != GE_PRIM_TRIANGLE_STRIP && prim != GE_PRIM_TRIANGLE_FAN) return false;
	if (gstate.isModeThrough() || gstate.isModeClear() || !gstate.isAlphaBlendEnabled()) return false;
	if (gstate.getBlendEq() != GE_BLENDMODE_MUL_AND_ADD || gstate.getBlendFuncA() != GE_SRCBLEND_SRCALPHA) return false;
	if (gstate.getBlendFuncB() != GE_DSTBLEND_INVSRCALPHA && !(gstate.getBlendFuncB() == GE_DSTBLEND_FIXB && gstate.getFixB() == 0xFFFFFF)) return false;
	return !gstate.isLogicOpEnabled() && !gstate.isStencilTestEnabled() && !(gstate.isDepthTestEnabled() && gstate.isDepthWriteEnabled());
}

void DrawEngineVulkan::StvCapaAntes(GEPrimitiveType prim, VulkanRenderManager *rm) {
	const bool cand = stvCapas > 0 && StvAbActivo() && StvCapaCandidato(prim);
	if (cand && rm->StvCapaVigente()) return;
	if (!cand && rm->StvCapaVigente()) StvCapaCerrar(rm);
	if (!cand) { rm->StvCapaAnular(); return; }
	rm->StvCapaAbrir();
	stvCapaArea_ = 0.0;
	stvCapaHumo_.clear();
}

// Area en pantalla de los triangulos, recortada al scissor por su caja. Alcanza con saber si pasa del minimo.
void DrawEngineVulkan::StvCapaMedir(const CpuClip &clip, int vertexCount) {
	if (!stvCapasLog && stvCapaArea_ * 10.0 >= stvCapasMin) return;
	const float *m = gstate_c.worldviewproj;
	const float sx = gstate.getViewportXScale(), sy = gstate.getViewportYScale();
	const float cx = gstate.getViewportXCenter() - gstate.getOffsetX(), cy = gstate.getViewportYCenter() - gstate.getOffsetY();
	const float X1 = gstate.getScissorX1(), Y1 = gstate.getScissorY1(), X2 = gstate.getScissorX2() + 1, Y2 = gstate.getScissorY2() + 1;
	double area = 0.0;
	// Una muestra pareja de hasta 16 triangulos por dibujo: esto corre en el hilo del GE, que es el mas cargado.
	const int paso = std::max(1, vertexCount / 3 / 16) | 1;   // impar: no cae siempre en la misma mitad de los rectangulos
	for (int t = 0; t + 2 < vertexCount; t += 3 * paso) {
		float x[3], y[3];
		bool ok = true;
		for (int i = 0; i < 3 && ok; i++) {
			const float *p = (const float *)(decoded_ + decIndex_[t + i] * clip.fmt.stride + clip.fmt.posoff);
			const float w = p[0] * m[3] + p[1] * m[7] + p[2] * m[11] + m[15];
			ok = w > 1e-6f;
			x[i] = (p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12]) * sx / w + cx;
			y[i] = (p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13]) * sy / w + cy;
		}
		if (!ok) continue;
		const float bx1 = std::min(x[0], std::min(x[1], x[2])), bx2 = std::max(x[0], std::max(x[1], x[2]));
		const float by1 = std::min(y[0], std::min(y[1], y[2])), by2 = std::max(y[0], std::max(y[1], y[2]));
		const float cw = std::min(bx2, X2) - std::max(bx1, X1), ch = std::min(by2, Y2) - std::max(by1, Y1);
		const float caja = (bx2 - bx1) * (by2 - by1);
		if (!(cw > 0.0f && ch > 0.0f && caja > 0.0f)) continue;
		area += 0.5 * fabsf((x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])) * (cw * ch / caja);
	}
	stvCapaArea_ += area * paso / (480.0 * 272.0);
}

void DrawEngineVulkan::StvCapaDespues(VulkanRenderManager *rm) {
	if (!stvCapas) return;
	if (!rm->StvCapaSumar()) return;
	const VulkanPipelineRasterStateKey &k = pipelineKey_;
	const bool suma = k.destColor == VK_BLEND_FACTOR_ONE, humo = k.destColor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
	const bool ok = lastPipeline_ && k.blendEnable && k.srcColor == VK_BLEND_FACTOR_SRC_ALPHA && (suma || humo) && k.blendOpColor == VK_BLEND_OP_ADD &&
		k.blendOpAlpha == VK_BLEND_OP_ADD && k.srcAlpha == VK_BLEND_FACTOR_ZERO && k.destAlpha == VK_BLEND_FACTOR_ONE && (k.colorWriteMask & 7) == 7 &&
		!k.depthWriteEnable && !k.stencilTestEnable && !k.logicOpEnable && k.depthCompareOp != VK_COMPARE_OP_EQUAL &&
		!fboTexBound_ && boundSecondary_ == VK_NULL_HANDLE && !gstate_c.textureIsFramebuffer;
	if (!ok) {
		stvCapasSt.rotos++;
		if (stvCapasLog >= 2)
			STV_LOG("STVCAPAS roto: blend=%d %d/%d a %d/%d mask=%x zw=%d st=%d zf=%d sec=%d texfb=%d", (int)k.blendEnable, (int)k.srcColor, (int)k.destColor, (int)k.srcAlpha, (int)k.destAlpha, (int)k.colorWriteMask,
				(int)k.depthWriteEnable, (int)k.stencilTestEnable, (int)k.depthCompareOp, boundSecondary_ != VK_NULL_HANDLE, gstate_c.textureIsFramebuffer);
		rm->StvCapaAnular();
		return;
	}
	if (humo) {
		for (const StvCapaHumo &h : stvCapaHumo_)
			if (h.pipeline == lastPipeline_) return;
		stvCapaHumo_.push_back(stvUltimo_);
	}
}

// God of War pasa del fuego a otro destino (el bloom): el tramo se cierra ahi, no en el dibujo siguiente.
void DrawEngineVulkan::StvCapaEnganchar() {
	framebufferManager_->stvAntesDeCambiar_ = [this]() {
		VulkanRenderManager *rm = (VulkanRenderManager *)draw_->GetNativeObject(Draw::NativeObject::RENDER_MANAGER);
		if (!stvCapas || numDrawVerts_ || !rm->StvCapaVigente()) return;
		StvCapaCerrar(rm);
		rm->StvCapaAnular();
	};
}

void DrawEngineVulkan::StvCapaCerrar(VulkanRenderManager *rm) {
	stvCapasSt.tramos++;
	stvCapasSt.area += stvCapaArea_;
	if (stvCapasLog >= 3) {
		static int n = 0, flip = 0;
		if (gpuStats.totals.numFlips != flip) { flip = gpuStats.totals.numFlips; n = flip % 60 == 0 ? 40 : 0; }
		if (n > 0 && n--) STV_LOG("STVCAPAS tramo: %d dibujos, %.2f pantallas, humo %d; lo corta fb=%06x through=%d clear=%d ab=%d %d/%d/%d fix %06x/%06x st=%d zt=%d f%d zw=%d prim=%d", rm->StvCapaDraws(), stvCapaArea_, (int)stvCapaHumo_.size(),
			gstate.getFrameBufRawAddress(), gstate.isModeThrough(), gstate.isModeClear(), gstate.isAlphaBlendEnabled(), (int)gstate.getBlendFuncA(), (int)gstate.getBlendFuncB(), (int)gstate.getBlendEq(), gstate.getFixA(), gstate.getFixB(),
			gstate.isStencilTestEnabled(), gstate.isDepthTestEnabled(), (int)gstate.getDepthTestFunction(), gstate.isDepthWriteEnabled(), (int)prevPrim_);
	}
	if (stvCapaArea_ * 10.0 < stvCapasMin) return;
	float fx, fy;
	Draw::Framebuffer *capa = framebufferManager_->StvCapasDestino(stvCapas, &fx, &fy);
	std::vector<std::pair<VKRGraphicsPipeline *, VKRGraphicsPipeline *>> cambios;
	bool listo = capa != nullptr;
	for (const StvCapaHumo &h : stvCapaHumo_) {
		if (!listo) break;
		VulkanPipelineRasterStateKey k = h.key;
		k.destAlpha = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
		k.colorWriteMask = 0xF;
		VulkanPipeline *p = h.pipeline ? pipelineManager_->GetOrCreatePipeline(rm, shaderManager_, pipelineLayout_, k, &h.fmt, h.vs, h.fs, h.hw, 0, 0, false) : nullptr;
		if (!p || !p->pipeline) listo = false;
		else cambios.push_back({ h.pipeline->pipeline, p->pipeline });
	}
	if (!listo || !rm->StvCapaCortar()) { stvCapasSt.sinDestino++; return; }
	framebufferManager_->StvCapasEmpezar(capa);
	rm->StvCapaPegar(fx, fy, cambios);
	framebufferManager_->StvCapasTerminar(capa);
	lastPipeline_ = nullptr;
	gstate_c.Dirty(DIRTY_BLEND_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE);
	if (gstate.isTextureMapEnabled()) gstate_c.Dirty(DIRTY_TEXTURE_IMAGE);
	stvCapasSt.hechos++;
	stvCapasSt.areaHecha += stvCapaArea_;
}

// ===== STV_PARTICULA_v1 (GPU/Common/StvParticula.h) ================================================
// Solo mezclas donde alfa 0 devuelve el destino, sin nada mas que escribir.
bool DrawEngineVulkan::StvParticulaCandidato(GEPrimitiveType prim) const {
	if (StvParticula::Modo() < 1 || !StvAbActivo()) return false;
	if (prim != GE_PRIM_TRIANGLES && prim != GE_PRIM_TRIANGLE_STRIP && prim != GE_PRIM_TRIANGLE_FAN) return false;
	if (gstate.isModeThrough() || gstate.isModeClear() || !gstate.isAlphaBlendEnabled() || !gstate.isTextureMapEnabled()) return false;
	if (gstate.getShadeMode() == GE_SHADE_FLAT) return false;   // la tira pasa a lista: no cambiar el vertice que manda
	if (gstate.getBlendEq() != GE_BLENDMODE_MUL_AND_ADD || gstate.getBlendFuncA() != GE_SRCBLEND_SRCALPHA) return false;
	if (gstate.getBlendFuncB() != GE_DSTBLEND_INVSRCALPHA && !(gstate.getBlendFuncB() == GE_DSTBLEND_FIXB && gstate.getFixB() == 0xFFFFFF)) return false;
	if (gstate.isLogicOpEnabled() || gstate.isStencilTestEnabled() || (gstate.isDepthTestEnabled() && gstate.isDepthWriteEnabled())) return false;
	if (gstate.getUVGenMode() != GE_TEXMAP_TEXTURE_COORDS || !gstate.isTextureAlphaUsed()) return false;
	if (gstate.getTextureFunction() != GE_TEXFUNC_MODULATE && gstate.getTextureFunction() != GE_TEXFUNC_REPLACE) return false;
	return true;
}

void DrawEngineVulkan::StvParticulaRecortar(CpuClip *clip, int *vertexCount) {
	using namespace StvParticula;
	Stats &st = St();
	st.draws++;
	const Cajas *cajas = textureCache_->StvCajasActuales();
	if (!cajas) {
		st.motivo[0]++;
		return;
	}
	// curTexture[XY]Offset no se mira: sin needShaderTexClamp nadie lo aplica, y queda el del ultimo framebuffer.
	if (gstate_c.needShaderTexClamp) { st.motivo[1]++; return; }
	if (cajas->w != gstate.getTextureWidth(0) || cajas->h != gstate.getTextureHeight(0) || gstate_c.curTextureWidth != cajas->w || gstate_c.curTextureHeight != cajas->h) { st.motivo[2]++; return; }
	const DecVtxFormat &f = clip->fmt;
	const int n = *vertexCount;
	if (f.w0fmt != 0 || f.uvfmt != DEC_FLOAT_2 || n > MAX_INDICES || clip->numVerts >= VERTEX_BUFFER_MAX - 8) { st.motivo[3]++; return; }
	// Un vertice nuevo copia color y normal: con luces que dependen de la posicion no daria el color interpolado.
	if (gstate.isLightingEnabled()) {
		for (int i = 0; i < 4; i++)
			if (gstate.isLightChanEnabled(i) && !gstate.isDirectionalLight(i)) { st.motivo[1]++; return; }
	}
	st.conCaja++;

	const bool conColor = f.c0fmt != 0;
	const bool alfaDeColor = conColor && (!gstate.isLightingEnabled() || (gstate.materialupdate & 1));
	const bool replace = gstate.getTextureFunction() == GE_TEXFUNC_REPLACE;
	const bool clampU = gstate.isTexCoordClampedS(), clampV = gstate.isTexCoordClampedT();
	const bool estad = Modo() >= 2;
	const int stride = f.stride;
	static u16 nuevos[MAX_INDICES / 3 * 15];
	int m = 0, nv = clip->numVerts;
	stvParticulaDe_.clear();
	auto vert = [&](int i) { return decoded_ + i * stride; };
	auto alfa = [&](int i) { return replace ? 255 : alfaDeColor ? (int)vert(i)[f.c0off + 3] : (int)gstate.getMaterialAmbientA(); };

	// El GE descarta entero un triangulo con un vertice fuera del rango de 4096 o de frente al plano cercano; un recorte
	// podria dejar adentro lo que descartaba. Esos se dejan como estan.
	const float *mt = gstate_c.worldviewproj;
	const float sx = gstate.getViewportXScale(), sy = gstate.getViewportYScale(), cx = gstate.getViewportXCenter(), cy = gstate.getViewportYCenter();
	auto enRango = [&](const V &v) {
		const float w = v.x * mt[3] + v.y * mt[7] + v.z * mt[11] + mt[15];
		if (!(w > 1e-6f)) return false;
		const float px = (v.x * mt[0] + v.y * mt[4] + v.z * mt[8] + mt[12]) * sx / w + cx;
		const float py = (v.x * mt[1] + v.y * mt[5] + v.z * mt[9] + mt[13]) * sy / w + cy;
		return px >= 1.0f && py >= 1.0f && px < 4095.0f && py < 4095.0f;
	};
	bool cambio = false;
	for (int t = 0; t + 2 < n; t += 3) {
		const u16 *ix = decIndex_ + t;
		if (m + 3 > (int)ARRAY_SIZE(nuevos)) return;
		// Los dos triangulos de un rectangulo usan el mismo alfa: con cajas distintas no coincidirian en la diagonal.
		int a = std::max(alfa(ix[0]), std::max(alfa(ix[1]), alfa(ix[2])));
		auto comparten = [&](int s) {
			if (s < 0 || s + 2 >= n) return false;
			int c = 0;
			for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) c += ix[i] == decIndex_[s + j];
			return c >= 2;
		};
		int alfaTanda = a;
		for (int s : { t - 3, t + 3 })
			if (comparten(s)) for (int j = 0; j < 3; j++) alfaTanda = std::max(alfaTanda, alfa(decIndex_[s + j]));
		if (estad) st.tri++;

		Rect r;
		bool recorta;
		if (!CajaUV(*cajas, alfaTanda, clampU, clampV, &r, &recorta)) { cambio = true; if (estad) st.fuera++; continue; }
		bool entero = !recorta;
		V p[3], q[8];
		if (!entero) {
			for (int i = 0; i < 3; i++) {
				const float *uv = (const float *)(vert(ix[i]) + f.uvoff), *pos = (const float *)(vert(ix[i]) + f.posoff);
				p[i] = { uv[0], uv[1], pos[0], pos[1], pos[2] };
				if (!enRango(p[i])) entero = true;
			}
			// Color y normal se copian: solo si son iguales en los tres.
			for (int i = 1; i < 3 && !entero; i++) {
				if (conColor && memcmp(vert(ix[0]) + f.c0off, vert(ix[i]) + f.c0off, 4) != 0) entero = true;
				if (f.c1fmt && memcmp(vert(ix[0]) + f.c1off, vert(ix[i]) + f.c1off, 4) != 0) entero = true;
				if (f.nrmfmt && gstate.isLightingEnabled() && memcmp(vert(ix[0]) + f.nrmoff, vert(ix[i]) + f.nrmoff, 12) != 0) entero = true;
			}
			if (entero && estad) st.raros++;
		}
		// Repetida, cada copia de la textura que toca el triangulo tiene su caja: el humo son rectangulos girados con UV
		// de -0,2 a 1,2. En un eje sin recorte hay una sola franja.
		int iu1 = 0, iu2 = 0, iv1 = 0, iv2 = 0;
		if (!entero) {
			const float umin = std::min(p[0].u, std::min(p[1].u, p[2].u)), umax = std::max(p[0].u, std::max(p[1].u, p[2].u));
			const float vmin = std::min(p[0].v, std::min(p[1].v, p[2].v)), vmax = std::max(p[0].v, std::max(p[1].v, p[2].v));
			if (!(umax - umin < 4.0f && vmax - vmin < 4.0f && fabsf(umin) < 64.0f && fabsf(vmin) < 64.0f)) {
				entero = true;
			} else {
				if (!clampU && !std::isinf(r.u1)) { iu1 = (int)ceilf(umin - r.u2); iu2 = (int)floorf(umax - r.u1); }
				if (!clampV && !std::isinf(r.v1)) { iv1 = (int)ceilf(vmin - r.v2); iv2 = (int)floorf(vmax - r.v1); }
				if ((iu2 - iu1 + 1) * (iv2 - iv1 + 1) > 9) entero = true;
			}
			if (entero && estad) st.raros++;
		}
		const int m0 = m;
		bool igual = false;
		for (int iv = iv1; iv <= iv2 && !entero && !igual; iv++) for (int iu = iu1; iu <= iu2; iu++) {
			const Rect ri = { r.u1 + iu, r.v1 + iv, r.u2 + iu, r.v2 + iv };
			const int k = Recortar(p, ri, q);
			if (k == 0) continue;
			if (k == 3 && memcmp(p, q, sizeof(p)) == 0) { igual = true; break; }
			if (nv + k > VERTEX_BUFFER_MAX - 1 || m + 15 > (int)ARRAY_SIZE(nuevos)) return;  // no entra: el dibujo queda como vino
			if (estad) st.uvDespues += Area(q, k);
			for (int i = 0; i < k; i++) {
				u8 *d = vert(nv + i);
				memcpy(d, vert(ix[0]), stride);
				stvParticulaDe_.push_back(ix[0]);
				memcpy(d + f.uvoff, &q[i].u, 8);
				memcpy(d + f.posoff, &q[i].x, 12);
			}
			for (int i = 1; i + 1 < k; i++) { nuevos[m++] = nv; nuevos[m++] = nv + i; nuevos[m++] = nv + i + 1; }
			nv += k;
		}
		if (estad && !entero) { st.uvAntes += Area(p, 3); if (igual) st.uvDespues += Area(p, 3); }
		if (entero || igual) {
			memcpy(nuevos + m, ix, 6); m += 3;
			if (estad) st.enteros++;
		} else {
			cambio = true;
			if (estad) { if (m == m0) st.fuera++; else st.recortados++; }
		}
	}
	if (!cambio) return;
	memcpy(decIndex_, nuevos, m * sizeof(u16));
	*vertexCount = m;
	if (clip->cpuLitStream) {
		cpuLitStream_.resize(nv * 8);
		for (int i = clip->numVerts; i < nv; i++) memcpy(&cpuLitStream_[i * 8], &cpuLitStream_[stvParticulaDe_[i - clip->numVerts] * 8], 8);
		clip->cpuLitStream = cpuLitStream_.data();
	}
	clip->numVerts = nv;
}

// ===== STV_SOMBRA_RECORTE_v1 =====================================================================
Mat4F32 ComputeFinalProjMatrix();  // DrawEngineCommon.cpp
static GEBufferFormat StvSomFmtTex(GETextureFormat f) { return f == GE_TFMT_8888 ? GE_FORMAT_8888 : GE_FORMAT_565; }
static bool StvSomTexFmtOk(GETextureFormat f) { return f == GE_TFMT_5650 || f == GE_TFMT_5551 || f == GE_TFMT_4444 || f == GE_TFMT_8888; }
static int StvSomTexStride() { return gstate.texbufwidth[0] & 0x7FF; }
static int StvSomPitchRT() { return gstate.FrameBufStride() * StvSombra::Bpp(gstate.FrameBufFormat()); }

// 0 = nada que hacer en la CPU, 1 = silueta (destino dentro de un area), 2 = proyeccion candidata.
int DrawEngineVulkan::StvSomClasificarHW() {
	using namespace StvSombra;
	if (Modo() < 1) return 0;
	VramIntacta();
	if (Areas().empty()) return 0;
	const u32 rt = gstate.getFrameBufAddress();
	const int pitch = StvSomPitchRT();
	int x, y;
	Area *aSil = nullptr;
	if (!gstate.isModeThrough() && !gstate.isModeClear() && (aSil = AreaDe(rt, pitch, &x, &y)) != nullptr) {
		// presupuesto por cuadro: GoS dibuja 4 siluetas (~2.700 vertices). Un area que recibe decenas de draws
		// 3D es la escena (en GoW CoO un borrado negro creaba un area sobre todo el framebuffer): dejar de
		// seguirla, sin gastar CPU transformando la escena entera.
		aSil->nSil++; aSil->nVert += numDrawVerts_ > 0 ? (int)ComputeNumVertsToDecode() : 0;
		if (aSil->nSil > 16 || aSil->nVert > 12000) { Invalidar(*aSil); return 0; }
		return 1;
	}
	const VirtualFramebuffer *vfb = framebufferManager_->GetCurrentRenderVFB();
	Escritura(rt, pitch, vfb ? vfb->height : 512);
	if (!Activo() || gstate.isModeThrough() || gstate.isModeClear() || !gstate.isTextureMapEnabled()) return 0;
	if (gstate.getUVGenMode() != GE_TEXMAP_TEXTURE_MATRIX || gstate.getUVProjMode() != GE_PROJMAP_POSITION) return 0;
	St().cand++;
	int r = 0;
	if (!gstate.isAlphaBlendEnabled() || gstate.getBlendEq() != GE_BLENDMODE_MUL_AND_ADD) r = 1;
	else if (gstate.getBlendFuncA() != GE_SRCBLEND_FIXA || gstate.getFixA() != 0 || gstate.getBlendFuncB() != GE_DSTBLEND_INVSRCCOLOR) r = 2;
	else if (gstate.getTextureFunction() != GE_TEXFUNC_REPLACE || gstate.isColorDoublingEnabled() || gstate.isFogEnabled()) r = 3;
	else if (gstate.isLogicOpEnabled() || gstate.isColorTestEnabled() || gstate.isStencilTestEnabled()) r = 4;
	else if (gstate.isDepthTestEnabled() && gstate.isDepthWriteEnabled()) r = 5;
	else if (!gstate.isTexCoordClampedS() || !gstate.isTexCoordClampedT()) r = 6;
	else if (!StvSomTexFmtOk(gstate.getTextureFormat())) r = 7;
	else if (!AreaDe(gstate.getTextureAddress(0), StvSomTexStride() * Bpp(StvSomFmtTex(gstate.getTextureFormat())), &x, &y)) r = 10;
	if (r) { St().rech[r]++; return 0; }
	return 2;
}

void DrawEngineVulkan::StvSomSilueta(GEPrimitiveType prim, int vertexCount, bool useElements, VulkanRenderManager *rm) {
	using namespace StvSombra;
	float m[16];
	ComputeFinalProjMatrix().Store(m);
	const DecVtxFormat &f = dec_->GetDecVtxFmt();
	static std::vector<float> xy;
	xy.resize((size_t)numDecodedVerts_ * 2);
	Caja c = { 1e9f, 1e9f, -1e9f, -1e9f };
	for (int i = 0; i < numDecodedVerts_; i++) {
		const float *p = (const float *)(decoded_ + i * f.stride + f.posoff);
		const float X = p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12];
		const float Y = p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13];
		const float W = p[0] * m[3] + p[1] * m[7] + p[2] * m[11] + m[15];
		if (!(W > 1e-4f)) { Escritura(gstate.getFrameBufAddress(), StvSomPitchRT()); return; }
		xy[i * 2] = X / W; xy[i * 2 + 1] = Y / W;
		c.x1 = std::min(c.x1, xy[i * 2]); c.y1 = std::min(c.y1, xy[i * 2 + 1]); c.x2 = std::max(c.x2, xy[i * 2]); c.y2 = std::max(c.y2, xy[i * 2 + 1]);
	}
	if (c.x1 > c.x2) return;
	// acotar el area de render del pase a la caja del draw (todos los vertices adelante de la camara: la caja
	// en pantalla contiene cada fragmento). Mismo mecanismo que el area de los draws through (f27).
	{
		const VirtualFramebuffer *vfb = framebufferManager_->GetCurrentRenderVFB();
		if (rm && vfb && vfb->renderScaleFactor > 0.0f) {
			const float e = vfb->renderScaleFactor;
			const int offX = std::max(gstate_c.curRTOffsetX, 0), offY = std::max(gstate_c.curRTOffsetY, 0);
			rm->StvAcotarProximoDraw(std::max(0, (int)floorf((c.x1 + offX) * e) - 2), std::max(0, (int)floorf((c.y1 + offY) * e) - 2),
				(int)ceilf((c.x2 + offX) * e) + 2, (int)ceilf((c.y2 + offY) * e) + 2);
		}
	}
	// v2: una caja por triangulo (la silueta ocupa mucho menos que su caja envolvente)
	if (prim == GE_PRIM_TRIANGLES && vertexCount >= 3) {
		bool ok = true;
		for (int i = 0; i < vertexCount && ok; i++) if ((useElements ? decIndex_[i] : i) >= numDecodedVerts_) ok = false;
		if (ok) {
			for (int t = 0; t + 2 < vertexCount; t += 3) {
				int k0 = useElements ? decIndex_[t] : t, k1 = useElements ? decIndex_[t + 1] : t + 1, k2 = useElements ? decIndex_[t + 2] : t + 2;
				const Caja ct = { std::min({ xy[k0 * 2], xy[k1 * 2], xy[k2 * 2] }), std::min({ xy[k0 * 2 + 1], xy[k1 * 2 + 1], xy[k2 * 2 + 1] }),
					std::max({ xy[k0 * 2], xy[k1 * 2], xy[k2 * 2] }), std::max({ xy[k0 * 2 + 1], xy[k1 * 2 + 1], xy[k2 * 2 + 1] }) };
				Sucio3D(gstate.getFrameBufAddress(), gstate.FrameBufStride(), gstate.FrameBufFormat(), ct);
			}
			return;
		}
	}
	Sucio3D(gstate.getFrameBufAddress(), gstate.FrameBufStride(), gstate.FrameBufFormat(), c);
}

// Devuelve false si el draw no cambia NADA (se puede saltear). Si devuelve true y el scissor quedo
// definido (*sx2 > *sx1), es la caja en pixeles de render del render target.
bool DrawEngineVulkan::StvSomProyeccion(GEPrimitiveType prim, int vertexCount, bool useElements, int *sx1, int *sy1, int *sx2, int *sy2, std::vector<StvSomSub> *subs) {
	using namespace StvSombra;
	*sx1 = *sy1 = *sx2 = *sy2 = 0;
	St().proyecciones++;
	if (prim != GE_PRIM_TRIANGLES) return true;
	const int bpp = Bpp(StvSomFmtTex(gstate.getTextureFormat()));
	int tx, ty;
	Area *a = AreaDe(gstate.getTextureAddress(0), StvSomTexStride() * bpp, &tx, &ty);
	if (!a) return true;
	const int tw = gstate.getTextureWidth(0), th = gstate.getTextureHeight(0);
	const Caja T = { (float)tx, (float)ty, (float)(tx + tw * bpp), (float)(ty + th) };   // bytes x filas
	if (!Dentro(T, a->rect)) return true;
	// v2: tiras de celdas sucias dentro de la textura, en TEXELS relativos a la textura
	static std::vector<Caja> tiras;
	a->Tiras(T, &tiras);
	if (tiras.empty()) { St().salteadas++; return false; }   // la casilla entera es cero: el draw no cambia nada
	const float inf = INFINITY;
	struct RU { float u0, u1, v0, v1; };
	static std::vector<RU> rs;
	rs.clear();
	for (const Caja &k : tiras) {
		const Caja R = { std::floor((std::max(k.x1, T.x1) - T.x1) / bpp), std::max(k.y1, T.y1) - T.y1, std::ceil((std::min(k.x2, T.x2) - T.x1) / bpp), std::min(k.y2, T.y2) - T.y1 };
		if (R.x1 >= R.x2 || R.y1 >= R.y2) continue;
		// un texel i influye en las muestras con u*tw en (i-0.5, i+1.5); 1 texel mas de margen. Borde + clamp -> infinito
		rs.push_back(RU{ R.x1 <= 1 ? -inf : (R.x1 - 1.5f) / tw, R.x2 >= tw - 1 ? inf : (R.x2 + 1.5f) / tw,
			R.y1 <= 1 ? -inf : (R.y1 - 1.5f) / th, R.y2 >= th - 1 ? inf : (R.y2 + 1.5f) / th });
	}
	if (rs.empty()) { St().salteadas++; return false; }
	float m[16];
	ComputeFinalProjMatrix().Store(m);
	const float *g = gstate.tgenMatrix;
	const DecVtxFormat &f = dec_->GetDecVtxFmt();
	static std::vector<V7> vs;
	vs.resize(numDecodedVerts_);
	for (int i = 0; i < numDecodedVerts_; i++) {
		const float *p = (const float *)(decoded_ + i * f.stride + f.posoff);
		V7 &v = vs[i];
		v.X = p[0] * m[0] + p[1] * m[4] + p[2] * m[8] + m[12];
		v.Y = p[0] * m[1] + p[1] * m[5] + p[2] * m[9] + m[13];
		v.Z = 0.0f;
		v.W = p[0] * m[3] + p[1] * m[7] + p[2] * m[11] + m[15];
		v.u = p[0] * g[0] + p[1] * g[3] + p[2] * g[6] + g[9];
		v.v = p[0] * g[1] + p[1] * g[4] + p[2] * g[7] + g[10];
		v.q = p[0] * g[2] + p[1] * g[5] + p[2] * g[8] + g[11];
	}
	static std::vector<u16> sec;
	const u16 *ind = decIndex_;
	if (!useElements) {
		sec.resize(vertexCount);
		for (int i = 0; i < vertexCount; i++) sec[i] = (u16)i;
		ind = sec.data();
	}
	for (int i = 0; i < vertexCount; i++) if (ind[i] >= numDecodedVerts_) return true;   // indices fuera: no tocar
	// bloques de pantalla de B px PSP: los que algun poligono recortado puede tocar
	const VirtualFramebuffer *vfb = framebufferManager_->GetCurrentRenderVFB();
	if (!vfb || vfb->renderScaleFactor <= 0.0f) return true;
	static int Bp = -1, Bb = -1, nB = 0;
	if (Bp < 0 || (++nB & 63) == 0) { Bp = std::max(2, StvPropDef("debug.stv.sombra.b", 8)); Bb = StvPropInt("debug.stv.sombra.bb"); }
	const int B = (StvAbFase() == 1 && Bb > 1) ? Bb : Bp;
	const int nbx = (vfb->width + B - 1) / B, nby = (vfb->height + B - 1) / B;
	static std::vector<uint8_t> bloques;
	bloques.assign((size_t)nbx * nby, 0);
	bool hay = false;
	// El recorte de f117 (vector por plano): sigue para sombra.alg=0 y como referencia de sombra.cmp=1.
	auto bloquesF117 = [&](std::vector<uint8_t> &bl, bool &hy) {
		std::vector<V7> pol;
		for (int t = 0; t + 2 < vertexCount; t += 3) {
			const V7 *tri[3] = { &vs[ind[t]], &vs[ind[t + 1]], &vs[ind[t + 2]] };
			// rechazo rapido: con q > 0 en los 3 vertices, la caja (u/q, v/q) del triangulo contiene la de cualquier punto
			bool qpos = tri[0]->q > 0 && tri[1]->q > 0 && tri[2]->q > 0;
			float tu0 = 0, tu1 = 0, tv0 = 0, tv1 = 0;
			if (qpos) {
				tu0 = tu1 = tri[0]->u / tri[0]->q; tv0 = tv1 = tri[0]->v / tri[0]->q;
				for (int k = 1; k < 3; k++) { const float u = tri[k]->u / tri[k]->q, v = tri[k]->v / tri[k]->q; tu0 = std::min(tu0, u); tu1 = std::max(tu1, u); tv0 = std::min(tv0, v); tv1 = std::max(tv1, v); }
			}
			for (const RU &r : rs) {
				if (qpos && (tu1 < r.u0 || tu0 > r.u1 || tv1 < r.v0 || tv0 > r.v1)) continue;
				for (int sgn = 0; sgn < 2; sgn++) {
					if (qpos && sgn == 1) continue;
					const float sg = sgn == 0 ? 1.0f : -1.0f;
					pol.assign({ *tri[0], *tri[1], *tri[2] });
					Recortar(pol, [](const V7 &v) { return v.W - 1e-4f; });
					Recortar(pol, [&](const V7 &v) { return sg * v.q; });
					if (std::isfinite(r.u0)) Recortar(pol, [&](const V7 &v) { return sg * (v.u - r.u0 * v.q); });
					if (std::isfinite(r.u1)) Recortar(pol, [&](const V7 &v) { return sg * (r.u1 * v.q - v.u); });
					if (std::isfinite(r.v0)) Recortar(pol, [&](const V7 &v) { return sg * (v.v - r.v0 * v.q); });
					if (std::isfinite(r.v1)) Recortar(pol, [&](const V7 &v) { return sg * (r.v1 * v.q - v.v); });
					if (pol.empty()) continue;
					float x1 = 1e9f, y1 = 1e9f, x2 = -1e9f, y2 = -1e9f;
					for (const V7 &v : pol) { const float x = v.X / v.W, y = v.Y / v.W; x1 = std::min(x1, x); y1 = std::min(y1, y); x2 = std::max(x2, x); y2 = std::max(y2, y); }
					const int bx1 = std::max(0, (int)std::floor((x1 - 1.0f) / B)), bx2 = std::min(nbx - 1, (int)std::floor((x2 + 1.0f) / B));
					const int by1 = std::max(0, (int)std::floor((y1 - 1.0f) / B)), by2 = std::min(nby - 1, (int)std::floor((y2 + 1.0f) / B));
					for (int by = by1; by <= by2; by++) for (int bx = bx1; bx <= bx2; bx++) { bl[(size_t)by * nbx + bx] = 1; hy = true; }
				}
			}
		}
	};
	if (Alg() == 0) {
		bloquesF117(bloques, hay);
	} else {
		// STV_SOMBRA_SINHEAP_v1: los mismos bloques que el de f117, sin memoria dinamica y sin repetir trabajo.
		//  - el polígono vive en un arreglo fijo (RecortarF, misma aritmetica que Recortar);
		//  - los recortes por W y por el signo de q son los mismos para todas las tiras: se hacen una vez por signo
		//    (el de f117 los repetia por tira con las mismas entradas: mismo resultado bit a bit);
		//  - marcar es un OR: si todos los bloques que el triangulo PUEDE tocar (CajaTriangulo) ya estan marcados,
		//    no puede agregar nada y se saltea; se vuelve a mirar cada vez que una tira marca un bloque nuevo.
		bool desborde = false;
		auto marcar = [&](const Poli &pol) {
			float x1 = 1e9f, y1 = 1e9f, x2 = -1e9f, y2 = -1e9f;
			for (int i = 0; i < pol.n; i++) { const float x = pol.v[i].X / pol.v[i].W, y = pol.v[i].Y / pol.v[i].W; x1 = std::min(x1, x); y1 = std::min(y1, y); x2 = std::max(x2, x); y2 = std::max(y2, y); }
			const int bx1 = std::max(0, (int)std::floor((x1 - 1.0f) / B)), bx2 = std::min(nbx - 1, (int)std::floor((x2 + 1.0f) / B));
			const int by1 = std::max(0, (int)std::floor((y1 - 1.0f) / B)), by2 = std::min(nby - 1, (int)std::floor((y2 + 1.0f) / B));
			bool nuevo = false;
			for (int by = by1; by <= by2; by++) for (int bx = bx1; bx <= bx2; bx++) {
				uint8_t &b = bloques[(size_t)by * nbx + bx];
				if (!b) { b = 1; nuevo = true; }
				hay = true;
			}
			return nuevo;
		};
		auto todos = [&](const int cb[4]) {
			for (int by = cb[1]; by <= cb[3]; by++) for (int bx = cb[0]; bx <= cb[2]; bx++) if (!bloques[(size_t)by * nbx + bx]) return false;
			return true;
		};
		// caja (u,v) que une todas las tiras: un triangulo con q > 0 que cae fuera de ella no pasa el rechazo rapido
		// de ninguna tira (comparaciones exactas contra el minimo/maximo), y el de f117 no le hacia nada
		RU U = rs[0];
		for (const RU &r : rs) { U.u0 = std::min(U.u0, r.u0); U.u1 = std::max(U.u1, r.u1); U.v0 = std::min(U.v0, r.v0); U.v1 = std::max(U.v1, r.v1); }
		for (int t = 0; t + 2 < vertexCount && !desborde; t += 3) {
			const V7 *tri[3] = { &vs[ind[t]], &vs[ind[t + 1]], &vs[ind[t + 2]] };
			St().tri++;
			bool qpos = tri[0]->q > 0 && tri[1]->q > 0 && tri[2]->q > 0;
			float tu0 = 0, tu1 = 0, tv0 = 0, tv1 = 0;
			if (qpos) {
				tu0 = tu1 = tri[0]->u / tri[0]->q; tv0 = tv1 = tri[0]->v / tri[0]->q;
				for (int k = 1; k < 3; k++) { const float u = tri[k]->u / tri[k]->q, v = tri[k]->v / tri[k]->q; tu0 = std::min(tu0, u); tu1 = std::max(tu1, u); tv0 = std::min(tv0, v); tv1 = std::max(tv1, v); }
				if (tu1 < U.u0 || tu0 > U.u1 || tv1 < U.v0 || tv0 > U.v1) { St().triFuera++; continue; }
			}
			int cb[4];
			const bool caja = CajaTriangulo(tri, B, nbx, nby, cb);
			if (caja && todos(cb)) { St().triSalto++; continue; }
			bool lleno = false;
			for (int sgn = 0; sgn < 2 && !lleno && !desborde; sgn++) {
				if (qpos && sgn == 1) continue;
				const float sg = sgn == 0 ? 1.0f : -1.0f;
				// los recortes por W y por el signo de q, recien cuando una tira acepta el triangulo
				Poli base;
				bool baseHecha = false;
				for (const RU &r : rs) {
					if (qpos && (tu1 < r.u0 || tu0 > r.u1 || tv1 < r.v0 || tv0 > r.v1)) continue;
					if (!baseHecha) {
						baseHecha = true;
						base.Tri(*tri[0], *tri[1], *tri[2]);
						if (!RecortarF(base, [](const V7 &v) { return v.W - 1e-4f; }) || !RecortarF(base, [&](const V7 &v) { return sg * v.q; })) { desborde = true; break; }
					}
					if (base.n == 0) break;   // vacio para todas las tiras
					St().recortes++;
					Poli pol;
					pol.Copiar(base);
					bool ok = true;
					if (ok && std::isfinite(r.u0)) ok = RecortarF(pol, [&](const V7 &v) { return sg * (v.u - r.u0 * v.q); });
					if (ok && std::isfinite(r.u1)) ok = RecortarF(pol, [&](const V7 &v) { return sg * (r.u1 * v.q - v.u); });
					if (ok && std::isfinite(r.v0)) ok = RecortarF(pol, [&](const V7 &v) { return sg * (v.v - r.v0 * v.q); });
					if (ok && std::isfinite(r.v1)) ok = RecortarF(pol, [&](const V7 &v) { return sg * (r.v1 * v.q - v.v); });
					if (!ok) { desborde = true; break; }
					if (pol.n == 0) continue;
					if (marcar(pol) && caja && todos(cb)) { St().llenos++; lleno = true; break; }
				}
			}
		}
		// un poligono que no entro en el arreglo (solo con NaN): sin recorte, el draw entero (exacto)
		if (desborde) { St().desbordes++; return true; }
		if (Cmp() >= 1) {
			static std::vector<uint8_t> ref;
			ref.assign(bloques.size(), 0);
			bool hayRef = false;
			bloquesF117(ref, hayRef);
			long dif = 0;
			for (size_t i = 0; i < ref.size(); i++) if (ref[i] != bloques[i]) dif++;
			if (hayRef != hay) dif++;
			St().cmpProy++;
			if (dif) { St().cmpProyDif++; St().cmpDif += dif; }
		}
	}
	if (!hay) { St().salteadas++; return false; }
	// bloques -> rectangulos disjuntos (tiras por fila, unidas con la fila anterior si coinciden)
	struct RB { int x1, y1, x2, y2; };
	static std::vector<RB> rb;
	rb.clear();
	for (int by = 0; by < nby; by++) {
		int bx = 0;
		while (bx < nbx) {
			while (bx < nbx && !bloques[(size_t)by * nbx + bx]) bx++;
			if (bx >= nbx) break;
			int e = bx;
			while (e < nbx && bloques[(size_t)by * nbx + e]) e++;
			bool unida = false;
			for (RB &k : rb) if (k.x1 == bx && k.x2 == e && k.y2 == by) { k.y2 = by + 1; unida = true; break; }
			if (!unida) rb.push_back(RB{ bx, by, e, by + 1 });
			bx = e;
		}
	}
	// cada rectangulo es un draw aparte (la malla entera se procesa otra vez: trabajo de vertices/tiler):
	// juntar hasta K rectangulos, siempre el par cuya caja unida agrega menos area. Solo se juntan pares
	// cuya caja unida no pisa otro rectangulo (los rectangulos tienen que seguir siendo disjuntos).
	// medido en vivo: 3 mejor que 1, 2 y sin limite. En la fase B del A/B se puede usar otro (sombra.kb).
	static int Kp = -1, Kb = -1, nK = 0;
	if (Kp < 0 || (++nK & 63) == 0) { Kp = std::max(1, StvPropDef("debug.stv.sombra.k", 3)); Kb = StvPropInt("debug.stv.sombra.kb"); }
	const int K = (StvAbFase() == 1 && Kb > 0) ? Kb : Kp;
	auto areaRB = [](const RB &r) { return (long)(r.x2 - r.x1) * (r.y2 - r.y1); };
	while ((int)rb.size() > K) {
		long mejor = -1; size_t mi = 0, mj = 0;
		for (size_t i = 0; i < rb.size(); i++) for (size_t j = i + 1; j < rb.size(); j++) {
			const RB u = { std::min(rb[i].x1, rb[j].x1), std::min(rb[i].y1, rb[j].y1), std::max(rb[i].x2, rb[j].x2), std::max(rb[i].y2, rb[j].y2) };
			bool pisa = false;
			for (size_t k = 0; k < rb.size() && !pisa; k++) {
				if (k == i || k == j) continue;
				if (rb[k].x1 < u.x2 && u.x1 < rb[k].x2 && rb[k].y1 < u.y2 && u.y1 < rb[k].y2) pisa = true;
			}
			if (pisa) continue;
			const long extra = areaRB(u) - areaRB(rb[i]) - areaRB(rb[j]);
			if (mejor < 0 || extra < mejor) { mejor = extra; mi = i; mj = j; }
		}
		if (mejor < 0) {
			// ningun par se puede juntar sin pisar: todo en una caja
			RB u = rb[0];
			for (const RB &r : rb) { u.x1 = std::min(u.x1, r.x1); u.y1 = std::min(u.y1, r.y1); u.x2 = std::max(u.x2, r.x2); u.y2 = std::max(u.y2, r.y2); }
			rb.assign(1, u);
			break;
		}
		const RB u = { std::min(rb[mi].x1, rb[mj].x1), std::min(rb[mi].y1, rb[mj].y1), std::max(rb[mi].x2, rb[mj].x2), std::max(rb[mi].y2, rb[mj].y2) };
		rb[mi] = u; rb.erase(rb.begin() + mj);
	}
	const float e = vfb->renderScaleFactor;
	const int offX = std::max(gstate_c.curRTOffsetX, 0), offY = std::max(gstate_c.curRTOffsetY, 0);
	float ux1 = 1e9f, uy1 = 1e9f, ux2 = -1e9f, uy2 = -1e9f;
	if (subs) subs->clear();
	for (const RB &k : rb) {
		StvSomSub q; q.primero = 0; q.cuenta = vertexCount;
		// bordes de bloque en px PSP -> render; los rectangulos son disjuntos en PSP y se redondean igual en los dos
		// lados, asi que tambien son disjuntos en render (cada pixel se dibuja a lo sumo una vez)
		q.x1 = (int)std::floor((k.x1 * B + offX) * e); q.x2 = (int)std::floor((k.x2 * B + offX) * e);
		q.y1 = (int)std::floor((k.y1 * B + offY) * e); q.y2 = (int)std::floor((k.y2 * B + offY) * e);
		if (subs) subs->push_back(q);
		ux1 = std::min(ux1, (float)q.x1); uy1 = std::min(uy1, (float)q.y1); ux2 = std::max(ux2, (float)q.x2); uy2 = std::max(uy2, (float)q.y2);
		St().areaRecorte2 += (double)(k.x2 - k.x1) * (k.y2 - k.y1) * B * B;
	}
	*sx1 = (int)ux1; *sy1 = (int)uy1; *sx2 = (int)ux2; *sy2 = (int)uy2;
	if (subs && subs->size() <= 1) subs->clear();   // uno solo: alcanza con el scissor de la caja
	St().recortadas++;
	return true;
}

// Camino por software (through, clears): reconocer el rectangulo de bytes cero y la copia del desenfoque.
void DrawEngineVulkan::StvSomThrough(const SoftwareTransformResult &result, bool esClear, GEPrimitiveType prim, const u16 *inds, int nInds) {
	using namespace StvSombra;
	if (Modo() < 1) return;
	VramIntacta();
	const u32 rt = gstate.getFrameBufAddress();
	const int st = gstate.FrameBufStride();
	const GEBufferFormat fmt = gstate.FrameBufFormat();
	const int pitch = StvSomPitchRT();
	const VirtualFramebuffer *vfb = framebufferManager_->GetCurrentRenderVFB();
	const int filas = vfb ? vfb->height : 512;
	const bool sinMascara = (gstate.getColorMask() & 0xFFFFFF) == 0 && !gstate.isLogicOpEnabled();
	// En 8888 el byte de alfa es el stencil: para que el resultado sea CERO tiene que quedar en 0.
	const bool alfaCero = fmt != GE_FORMAT_8888 ||
		(gstate.isStencilTestEnabled() && gstate.getStencilTestFunction() == GE_COMP_ALWAYS && gstate.getStencilOpZPass() == GE_STENCILOP_ZERO &&
		 gstate.getStencilOpZFail() == GE_STENCILOP_ZERO && gstate.getStencilOpSFail() == GE_STENCILOP_ZERO && gstate.getStencilWriteMask() == 0);
	if (esClear) {
		const bool alfaOk = fmt != GE_FORMAT_8888 || (gstate.isClearModeAlphaMask() && (result.color >> 24) == 0);
		if (gstate.isClearModeColorMask() && sinMascara && (result.color & 0xFFFFFF) == 0 && alfaOk) {
			Caja c = result.stvBboxValido ? Caja{ result.stvBbox[0], result.stvBbox[1], result.stvBbox[2], result.stvBbox[3] }
				: Caja{ 0, 0, (float)(vfb ? vfb->width : 0), (float)filas };
			Negro(rt, st, fmt, c);
		} else if (gstate.isClearModeColorMask() || gstate.isClearModeAlphaMask()) {
			Escritura(rt, pitch, filas);
		}
		return;
	}
	const bool through = gstate.isModeThrough();
	const bool cubre = through && result.stvBboxValido && result.stvCubre;
	const bool testsOk = !gstate.isColorTestEnabled() && (!gstate.isAlphaTestEnabled() || gstate.getAlphaTestFunction() == GE_COMP_ALWAYS) &&
		(!gstate.isDepthTestEnabled() || gstate.getDepthTestFunction() == GE_COMP_ALWAYS) &&
		(!gstate.isStencilTestEnabled() || gstate.getStencilTestFunction() == GE_COMP_ALWAYS);
	const Caja dst = { result.stvBbox[0], result.stvBbox[1], result.stvBbox[2], result.stvBbox[3] };
	const TransformedVertex *tv = transformed_;   // un vertice por vertice decodificado (antes de expandir rects)
	// vertices de ESTE draw (por indices; el buffer puede tener restos). En rectangulos el color sale del
	// SEGUNDO vertice de cada par (el primero se ignora).
	const bool rects = prim == GE_PRIM_RECTANGLES;
	bool indOk = tv && inds && nInds > 0;
	for (int i = 0; indOk && i < nInds; i++) if (inds[i] >= numDecodedVerts_) indOk = false;
	if (cubre && testsOk && sinMascara && indOk) {
		if (!gstate.isTextureMapEnabled()) {
			bool negro = true, opaco = true;
			for (int i = rects ? 1 : 0; i < nInds; i += rects ? 2 : 1) {
				const u32 c = tv[inds[i]].color0_32;
				if (c & 0xFFFFFF) negro = false;
				if ((c >> 24) != 0xFF) opaco = false;
			}
			const bool blendCopia = !gstate.isAlphaBlendEnabled() ||
				(opaco && gstate.getBlendEq() == GE_BLENDMODE_MUL_AND_ADD && gstate.getBlendFuncA() == GE_SRCBLEND_SRCALPHA && gstate.getBlendFuncB() == GE_DSTBLEND_INVSRCALPHA);
			if (negro && blendCopia && alfaCero) { Negro(rt, st, fmt, dst); return; }
		} else if (!gstate.isAlphaBlendEnabled() && !gstate.isColorDoublingEnabled() && StvSomTexFmtOk(gstate.getTextureFormat()) && fmt != GE_FORMAT_8888) {
			bool blanco = true;
			for (int i = rects ? 1 : 0; i < nInds; i += rects ? 2 : 1) if ((tv[inds[i]].color0_32 & 0xFFFFFF) != 0xFFFFFF) blanco = false;
			const GETexFunc fn = gstate.getTextureFunction();
			const u32 ta = gstate.getTextureAddress(0);
			if (fn == GE_TEXFUNC_REPLACE || (fn == GE_TEXFUNC_MODULATE && blanco)) {
				// en through las UV de transformed_ estan en TEXELS de la textura (origen = su direccion)
				float u1 = 1e9f, v1 = 1e9f, u2 = -1e9f, v2 = -1e9f;
				for (int i = 0; i < nInds; i++) {
					const TransformedVertex &t = tv[inds[i]];
					const float tu = rects ? t.u : t.u * gstate_c.curTextureWidth, tvv = rects ? t.v : t.v * gstate_c.curTextureHeight;  // 2.0: sin expandir, solo los rectangulos quedan en texels
					u1 = std::min(u1, tu); u2 = std::max(u2, tu); v1 = std::min(v1, tvv); v2 = std::max(v2, tvv);
				}
				const Caja src = { u1, v1, u2, v2 };
				const int tw = gstate.getTextureWidth(0), th = gstate.getTextureHeight(0);
				const bool cs = gstate.isTexCoordClampedS(), ct = gstate.isTexCoordClampedT();
				const bool clamp[4] = { cs && fabsf(src.x1) < 0.01f, ct && fabsf(src.y1) < 0.01f, cs && fabsf(src.x2 - tw) < 0.01f, ct && fabsf(src.y2 - th) < 0.01f };
				const int sbpp = Bpp(StvSomFmtTex(gstate.getTextureFormat()));
				Copia(ta, StvSomTexStride(), sbpp, src, clamp, rt, st, Bpp(fmt), dst);
				return;
			}
		}
	}
	Escritura(rt, pitch, filas);
}

void DrawEngineVulkan::Flush() {
	if (!numDrawVerts_) {
		return;
	}

	VulkanRenderManager *renderManager = (VulkanRenderManager *)draw_->GetNativeObject(Draw::NativeObject::RENDER_MANAGER);

	renderManager->AssertInRenderPass();

	PROFILE_THIS_SCOPE("flush");
	GEPrimitiveType prim = prevPrim_;
	StvCapaAntes(prim, renderManager);  // STV_CAPAS_v1

	// Always use software for flat shading to fix the provoking index
	// if the provoking vertex extension is not available.
	bool provokingVertexOk = gstate.getShadeMode() != GE_SHADE_FLAT;
	if (renderManager->GetVulkanContext()->GetDeviceFeatures().enabled.provokingVertex.provokingVertexLast) {
		provokingVertexOk = true;
	}
	bool useHWTransform = CanUseHardwareTransform(prim) && provokingVertexOk;
	if (clipInfoFlags_ & ClipInfoFlags::Valid) {
		if (clipInfoFlags_ & ClipInfoFlags::SoftClipCull) {
			useHWTransform = false;
		}
	}
	CheckSkinnedMinMaxZ(useHWTransform);
	if (clipInfoFlags_ != lastClipInfoFlags_) {
		ClipInfoFlags changed = (ClipInfoFlags)((u32)clipInfoFlags_ ^ (u32)lastClipInfoFlags_);
		if (changed & (ClipInfoFlags::DepthClampFragment | ClipInfoFlags::MinMaxZDiscard)) {
			gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE | DIRTY_RASTER_STATE);
		}
		if (changed & ClipInfoFlags::NoNearClip) {
			gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE);
		}
		if (changed & ClipInfoFlags::FlatZ) {
			gstate_c.Dirty(DIRTY_TEXTURE_PARAMS);
		}
		lastClipInfoFlags_ = clipInfoFlags_;
	}

	// Is this still needed?
	if (useHWTransform != lastUseHwTransform_) {
		// Need to re-evaluate software transform fallbacks.
		gstate_c.Dirty(DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE | DIRTY_RASTER_STATE);
		lastUseHwTransform_ = useHWTransform;
	}

	// TODO: Here we can check depths_ to see if we need to fall back to software transform for clipping.

	// The optimization to avoid indexing isn't really worth it on Vulkan since it means creating more pipelines.
	// This could be avoided with the new dynamic state extensions, but not available enough on mobile.
	const bool forceIndexed = draw_->GetDeviceCaps().verySlowShaderCompiler;

	CpuClip cpuClip = BeginCpuClip(useHWTransform);

	static int stvZLogVisto = 0, stvZLogCuadro = -1, stvZLogN = 0, stvZLogMirado = -1;
	if (gpuStats.totals.numFlips != stvZLogMirado) {
		stvZLogMirado = gpuStats.totals.numFlips;
		const int pedido = StvPropInt("debug.stv.zlog");
		if (pedido && pedido != stvZLogVisto) { stvZLogVisto = pedido; stvZLogCuadro = stvZLogMirado + 1; stvZLogN = 0; STV_LOG("ZL inicio %d", pedido); }
	}
	const bool stvZLogActivo = stvZLogMirado == stvZLogCuadro;
	const u8 *stvZVerts = nullptr;
	if (stvZLogActivo && !useHWTransform) {
		STV_LOG("ZL %d SOFT fb=%06x z=%d/%d/%d p=%d through=%d cl=%x", stvZLogN++, gstate.getFrameBufRawAddress(), gstate.isDepthTestEnabled(), gstate.getDepthTestFunction(), gstate.isDepthWriteEnabled(), (int)prim, gstate.isModeThrough(), (int)clipInfoFlags_);
	}

	if (useHWTransform) {
		uint32_t vbOffset;

		VkBuffer vbuf = VK_NULL_HANDLE;
		int vertexCount;
		int maxIndex;
		bool useElements;
		// STV_SOMBRA_RECORTE_v1: 1 silueta, 2 proyeccion (necesitan posiciones en CPU)
		int stvSomTipo = StvSomClasificarHW();
		if (cpuClip.active && stvSomTipo != 0) {
			// Los vertices salen recortados y en otro formato: la silueta ensucia todo el destino y la proyeccion va entera.
			if (stvSomTipo == 1) StvSombra::Escritura(gstate.getFrameBufAddress(), StvSomPitchRT());
			stvSomTipo = 0;
		}
		// STV_PARTICULA_v1: los vertices se suben despues de aplicar la textura, que es cuando se sabe que recortar.
		const bool stvParticula = stvSomTipo == 0 && !useDepthRaster_ && StvParticulaCandidato(prim);
		if (stvParticula) {
			if (cpuClip.active) {
				DecodeClipCull(&cpuClip, &prim, &vertexCount, &maxIndex, &useElements);
			} else {
				DecodeVerts(dec_, decoded_);
				cpuClip.numVerts = numDecodedVerts_;
			}
		} else if (cpuClip.active || (lastVType_ & GE_VTYPE_WEIGHT_MASK) || stvSomTipo != 0) {
			// If skinning, or clipping on the CPU, we're predecoding into "decoded". So make sure we're done, then
			// push that content.
			if (cpuClip.active) {
				DecodeClipCull(&cpuClip, &prim, &vertexCount, &maxIndex, &useElements);
			} else {
				DecodeVerts(dec_, decoded_);
				cpuClip.numVerts = numDecodedVerts_;
			}
			VkDeviceSize size = cpuClip.numVerts * cpuClip.fmt.stride;
			u8 *dest = (u8 *)pushVertex_->Allocate(size, 4, &vbuf, &vbOffset);
			memcpy(dest, decoded_, size);
		} else {
			// Figure out how much pushbuffer space we need to allocate.
			int vertsToDecode = ComputeNumVertsToDecode();
			// Decode directly into the pushbuffer
			u8 *dest = pushVertex_->Allocate(vertsToDecode * dec_->GetDecVtxFmt().stride, 4, &vbuf, &vbOffset);
			DecodeVerts(dec_, dest);
			stvZVerts = dest;
		}

		if (!cpuClip.active) {
			// Los recortes trabajan con listas de triangulos: una tira suelta no se convierte si no se fuerza (Chains of
			// Olympus proyecta la sombra con cientos de tiras).
			DecodeIndsAndGetData(&prim, &vertexCount, &maxIndex, &useElements, stvParticula || stvSomTipo != 0);
		}
		gpuStats.perFrame.numVertsDrawn += vertexCount;
		// STV_SOMBRA_RECORTE_v1
		bool stvSomSaltar = false;
		int stvSx1 = 0, stvSy1 = 0, stvSx2 = 0, stvSy2 = 0;
		if (stvSomTipo == 1) StvSomSilueta(prim, vertexCount, useElements, renderManager);
		static std::vector<StvSomSub> stvSubs;
		stvSubs.clear();
		if (stvSomTipo == 2) stvSomSaltar = !StvSomProyeccion(prim, vertexCount, useElements, &stvSx1, &stvSy1, &stvSx2, &stvSy2, &stvSubs);
		if (StvDrawNulo()) stvSomSaltar = true;  // STV_DRAW_NULO_v1

		VkBuffer cpuLitBuf = VK_NULL_HANDLE;
		uint32_t cpuLitOffset = 0;
		auto stvSubirCpuLit = [&]() {
			if (!cpuClip.cpuLit) return;
			if (cpuClip.cpuLitStream) {
				const uint32_t size = cpuClip.numVerts * 8;
				u8 *dest = (u8 *)pushVertex_->Allocate(size, 4, &cpuLitBuf, &cpuLitOffset);
				memcpy(dest, cpuClip.cpuLitStream, size);
			} else {
				cpuLitBuf = ZeroCpuLitStream(renderManager);
			}
		};
		if (!stvParticula) stvSubirCpuLit();

		bool hasColor = (lastVType_ & GE_VTYPE_COL_MASK) != GE_VTYPE_COL_NONE;
		if (gstate.isModeThrough()) {
			gstate_c.vertexFullAlpha = gstate_c.vertexFullAlpha && (hasColor || gstate.getMaterialAmbientA() == 255);
		} else {
			gstate_c.vertexFullAlpha = gstate_c.vertexFullAlpha && ((hasColor && (gstate.materialupdate & 1)) || gstate.getMaterialAmbientA() == 255) && (!gstate.isLightingEnabled() || gstate.getAmbientA() == 255);
		}

		bool textureNeedsApply = false;
		if (gstate_c.IsDirty(DIRTY_TEXTURE_IMAGE | DIRTY_TEXTURE_PARAMS) && !gstate.isModeClear() && gstate.isTextureMapEnabled()) {
			gstate_c.Clean(DIRTY_TEXTURE_IMAGE | DIRTY_TEXTURE_PARAMS);
			const TextureApplyResult textureResult = textureCache_->ApplyTexture(true);
			textureCache_->ApplySampler(textureResult, clipInfoFlags_ & ClipInfoFlags::FlatZ, false);
			textureCache_->GetVulkanHandles(imageView, sampler);
			if (imageView == VK_NULL_HANDLE)
				imageView = (VkImageView)draw_->GetNativeObject(gstate_c.textureIsArray ? Draw::NativeObject::NULL_IMAGEVIEW_ARRAY : Draw::NativeObject::NULL_IMAGEVIEW);
			if (sampler == VK_NULL_HANDLE)
				sampler = nullSampler_;
		} else if (gstate.getTextureAddress(0) == (gstate.getFrameBufRawAddress() | 0x04000000)) {
			// This catches the case of clearing a texture.
			gstate_c.Dirty(DIRTY_TEXTURE_IMAGE);
		}

		if (stvParticula) {  // STV_PARTICULA_v1
			if (prim == GE_PRIM_TRIANGLES) StvParticulaRecortar(&cpuClip, &vertexCount);
			if (prim == GE_PRIM_TRIANGLES && renderManager->StvCapaVigente()) StvCapaMedir(cpuClip, vertexCount);  // STV_CAPAS_v1
			stvSubirCpuLit();
			const VkDeviceSize size = cpuClip.numVerts * cpuClip.fmt.stride;
			u8 *dest = (u8 *)pushVertex_->Allocate(size, 4, &vbuf, &vbOffset);
			memcpy(dest, decoded_, size);
		}

		StvVaryings();  // STV_VARYINGS_v1

		if (!lastPipeline_ || gstate_c.IsDirty(DIRTY_BLEND_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE) || prim != lastPrim_) {
			if (prim != lastPrim_ || gstate_c.IsDirty(DIRTY_BLEND_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE | DIRTY_DEPTHSTENCIL_STATE)) {
				ConvertStateToVulkanKey(*framebufferManager_, shaderManager_, prim, pipelineKey_, dynState_);
			}

			VShaderID vshaderID;
			FShaderID fshaderID;

			shaderManager_->GetShaderIDs(prim, dec_->VertexType(), &vshaderID, &fshaderID, pipelineState_, true, cpuClip.ShaderFlags(clipInfoFlags_));
			_dbg_assert_msg_(vshaderID.Bit(VS_BIT_USE_HW_TRANSFORM) == true, "Bad vshader ID");
			VulkanPipeline *pipeline = pipelineManager_->GetOrCreatePipeline(renderManager, shaderManager_, pipelineLayout_, pipelineKey_, &cpuClip.fmt, vshaderID, fshaderID, true, 0, framebufferManager_->GetMSAALevel(), false);
			if (stvCapas) stvUltimo_ = { pipeline, pipelineKey_, cpuClip.fmt, vshaderID, fshaderID, true };  // STV_CAPAS_v1
			if (!pipeline || !pipeline->pipeline) {
				// Already logged, let's bail out.
				ResetAfterSkippedDraw();
				return;
			}
			BindShaderBlendTex();  // This might cause copies so important to do before BindPipeline.

			if (!renderManager->BindPipeline(pipeline->pipeline, pipeline->pipelineFlags, pipelineLayout_)) {
				ResetAfterSkippedDraw();
				return;
			}
			if (pipeline != lastPipeline_) {
				if (lastPipeline_ && !(lastPipeline_->UsesBlendConstant() && pipeline->UsesBlendConstant())) {
					gstate_c.Dirty(DIRTY_BLEND_STATE);
				}
				lastPipeline_ = pipeline;
			}
			ApplyDrawStateLate(renderManager, false, 0, pipeline->UsesBlendConstant());
			gstate_c.Clean(DIRTY_BLEND_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_RASTER_STATE | DIRTY_VIEWPORTSCISSOR_STATE);
			gstate_c.Dirty(dirtyRequiresRecheck_);
			dirtyRequiresRecheck_ = 0;
			lastPipeline_ = pipeline;
		}
		lastPrim_ = prim;

		// STV_SOMBRA_RECORTE_v1: scissor = (scissor del juego) ∩ (caja donde la sombra puede cambiar algo)
		if (stvSx2 > stvSx1 && stvSy2 > stvSy1 && !stvSomSaltar) {
			const int x1 = std::max(stvSx1, dynState_.scissor.x), y1 = std::max(stvSy1, dynState_.scissor.y);
			const int x2 = std::min(stvSx2, dynState_.scissor.x + dynState_.scissor.width), y2 = std::min(stvSy2, dynState_.scissor.y + dynState_.scissor.height);
			if (x2 <= x1 || y2 <= y1) {
				stvSomSaltar = true;
			} else {
				renderManager->SetScissor(x1, y1, x2 - x1, y2 - y1);
				gstate_c.Dirty(DIRTY_VIEWPORTSCISSOR_STATE);   // el proximo draw vuelve a fijar el scissor del juego
				StvSombra::St().areaTotal += (double)dynState_.scissor.width * dynState_.scissor.height;
				StvSombra::St().areaRecorte += (double)(x2 - x1) * (y2 - y1);
			}
		}

		dirtyUniforms_ |= shaderManager_->UpdateUniforms(framebufferManager_->UseBufferedRendering(), false);
		UpdateUBOs();
		if (stvZLogActivo) {
			// STV_ZLOG_v1 (instrument): one line per hardware transformed draw of one frame, to compare the passes over a
			// surface. Hashes: positions in drawing order, and what the vertex shader takes the position from.
			const u8 *stvV = stvZVerts ? stvZVerts : (const u8 *)decoded_;
			auto mezcla = [](u32 h, const void *p, size_t n) { const u8 *b = (const u8 *)p; for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u; return h; };
			u32 hOrden = 2166136261u, hSuma = 0;
			for (int i = 0; i < vertexCount; i++) {
				const int v = useElements ? decIndex_[i] : i;
				const u32 h1 = mezcla(2166136261u, stvV + v * cpuClip.fmt.stride + cpuClip.fmt.posoff, 12);
				hOrden = (hOrden ^ h1) * 16777619u;
				hSuma += h1;
			}
			const UB_VS_FS_Base &u = shaderManager_->StvUbBase();
			VShaderID stvVs; FShaderID stvFs;
			shaderManager_->GetShaderIDs(prim, dec_->VertexType(), &stvVs, &stvFs, pipelineState_, true, cpuClip.ShaderFlags(clipInfoFlags_));
			STV_LOG("ZL %d fb=%06x z=%d/%d/%d p=%d n=%d e=%d nd=%d cl=%x cpu=%d hO=%08x hS=%08x P=%08x V=%08x W=%08x vp=%08x xy=%08x ro=%08x vs=%08x%08x fs=%08x%08x cull=%d rev=%d rango=%d-%d zc=%.1f zs=%.1f", stvZLogN++,
				gstate.getFrameBufRawAddress(), gstate.isDepthTestEnabled(), gstate.getDepthTestFunction(), gstate.isDepthWriteEnabled(), (int)prim, vertexCount, useElements, numDrawVerts_,
				(int)clipInfoFlags_, cpuClip.active, hOrden, hSuma, mezcla(1, u.proj, sizeof(u.proj)), mezcla(1, u.view, sizeof(u.view)), mezcla(1, u.world, sizeof(u.world)),
				mezcla(mezcla(1, u.vpScale, 12), u.vpOffset, 12), mezcla(1, u.xywh, sizeof(u.xywh)), mezcla(1, u.rasterOffset, 8), (u32)((u64)stvVs.d >> 32), (u32)stvVs.d, (u32)((u64)stvFs.d >> 32), (u32)stvFs.d,
				gstate.isCullEnabled() ? 1 + gstate.getCullMode() : 0, (int)BatchTrianglesReversed(),
				gstate.getDepthRangeMin(), gstate.getDepthRangeMax(), gstate.getViewportZCenter(), gstate.getViewportZScale());
		}

		int descCount = 5;
		int descSetIndex;
		PackedDescriptor *descriptors = renderManager->PushDescriptorSet(descCount, &descSetIndex);
		descriptors[0].image.view = imageView;
		descriptors[0].image.sampler = sampler;

		descriptors[1].image.view = boundSecondary_;
		descriptors[1].image.sampler = samplerSecondaryNearest_;

		descriptors[2].image.view = boundDepal_;
		descriptors[2].image.sampler = (boundDepal_ && boundDepalSmoothed_) ? samplerSecondaryLinear_ : samplerSecondaryNearest_;

		descriptors[3].buffer.buffer = baseBuf;
		descriptors[3].buffer.range = ShaderManagerVulkan::BaseBufferSize();
		descriptors[3].buffer.offset = 0;

		descriptors[4].buffer.buffer = lightBuf;
		descriptors[4].buffer.range = sizeof(UB_VS_Lights);
		descriptors[4].buffer.offset = 0;

		// TODO: Can we avoid binding all three when not needed? Same below for hardware transform.
		// Think this will require different descriptor set layouts.
		const uint32_t dynamicUBOOffsets[2] = {
			baseUBOOffset, lightUBOOffset,
		};
		if (useElements) {
			if (vertexCount > 0) {
				StvDescribirPrimerDraw(renderManager, (int)prim, vertexCount, true);
				VkBuffer ibuf;
				u32 ibOffset = (uint32_t)pushIndex_->Push(decIndex_, sizeof(uint16_t) * vertexCount, 4, &ibuf);
				if (stvSomSaltar) {
					// no cambia ningun pixel
				} else if (!stvSubs.empty()) {
					// STV_SOMBRA_RECORTE_v1: un draw por grupo de triangulos, cada uno con su scissor (cada triangulo se dibuja UNA vez)
					const int gx1 = dynState_.scissor.x, gy1 = dynState_.scissor.y, gx2 = gx1 + dynState_.scissor.width, gy2 = gy1 + dynState_.scissor.height;
					for (const StvSomSub &q : stvSubs) {
						const int x1 = std::max(q.x1, gx1), y1 = std::max(q.y1, gy1), x2 = std::min(q.x2, gx2), y2 = std::min(q.y2, gy2);
						if (x2 <= x1 || y2 <= y1) continue;
						renderManager->SetScissor(x1, y1, x2 - x1, y2 - y1);
						StvSombra::St().areaRecorte2 += (double)(x2 - x1) * (y2 - y1);
						renderManager->DrawIndexed(descSetIndex, ARRAY_SIZE(dynamicUBOOffsets), dynamicUBOOffsets, vbuf, vbOffset, ibuf, ibOffset + q.primero * sizeof(uint16_t), q.cuenta, 1, cpuLitBuf, cpuLitOffset);
					}
					gstate_c.Dirty(DIRTY_VIEWPORTSCISSOR_STATE);
				} else {
					renderManager->DrawIndexed(descSetIndex, ARRAY_SIZE(dynamicUBOOffsets), dynamicUBOOffsets, vbuf, vbOffset, ibuf, ibOffset, vertexCount, 1, cpuLitBuf, cpuLitOffset);
				}
			}
		} else {
			StvDescribirPrimerDraw(renderManager, (int)prim, vertexCount, true);
			if (!stvSomSaltar)
				renderManager->Draw(descSetIndex, ARRAY_SIZE(dynamicUBOOffsets), dynamicUBOOffsets, vbuf, vbOffset, vertexCount, 0, cpuLitBuf, cpuLitOffset);
		}
		if (useDepthRaster_) {
			DepthRasterSubmitHW(prim, vertexCount, cpuClip);
		}
	} else {
		gpuStats.perFrame.numSoftTransformedDraws++;

		PROFILE_LABEL("soft");
		int prevDecodedVerts = numDecodedVerts_;

		DecodeVerts(dec_, decoded_);
		int vertexCount = DecodeInds();

		bool hasColor = (lastVType_ & GE_VTYPE_COL_MASK) != GE_VTYPE_COL_NONE;
		if (gstate.isModeThrough()) {
			gstate_c.vertexFullAlpha = gstate_c.vertexFullAlpha && (hasColor || gstate.getMaterialAmbientA() == 255);
		} else {
			gstate_c.vertexFullAlpha = gstate_c.vertexFullAlpha && ((hasColor && (gstate.materialupdate & 1)) || gstate.getMaterialAmbientA() == 255) && (!gstate.isLightingEnabled() || gstate.getAmbientA() == 255);
		}

		gpuStats.perFrame.numVertsDrawn += vertexCount;
		prim = IndexGenerator::GeneralPrim((GEPrimitiveType)drawInds_[0].prim);

		// At this point, the output is always an indexed triangle/line/point list, no strips/fans.

		// At this point, rect and line primitives are still preserved as such. So, it's the best time to do software depth raster.
		// We could piggyback on the viewport transform below, but it gets complicated since it's different per-backend. Which we really
		// should clean up one day...
		if (useDepthRaster_) {
			DepthRasterPredecoded(prim, decoded_, numDecodedVerts_, dec_, vertexCount);
		}

		u16 *inds = decIndex_;

		if (gstate.getShadeMode() == GE_SHADE_FLAT) {
			if (!renderManager->GetVulkanContext()->GetDeviceFeatures().enabled.provokingVertex.provokingVertexLast) {
				// If we can't have the hardware do it, we need to rotate the index buffer to simulate a different provoking vertex.
				// We do this before line expansion etc.
				IndexBufferProvokingLastToFirst(prim, inds, vertexCount);
			}
		}

		bool textureNeedsApply = false;
		TextureApplyResult textureResult;
		if (gstate_c.IsDirty(DIRTY_TEXTURE_IMAGE | DIRTY_TEXTURE_PARAMS) && !gstate.isModeClear() && gstate.isTextureMapEnabled()) {
			gstate_c.Clean(DIRTY_TEXTURE_IMAGE | DIRTY_TEXTURE_PARAMS);
			gstate_c.dstSquared = false;

			textureResult = textureCache_->ApplyTexture(true);
			// NOTE: After this is set, we MUST call ApplyTexture before returning.
			textureNeedsApply = true;
		} else if (gstate.getTextureAddress(0) == (gstate.getFrameBufRawAddress() | 0x04000000)) {
			// This catches the case of clearing a texture.
			gstate_c.Dirty(DIRTY_TEXTURE_IMAGE);
		}

		// STV_PARTICULA_v1: la tanda viene por aca si uno de sus vertices queda detras de la camara: es el humo cercano, el mas grande.
		int stvNumVerts = numDecodedVerts_;
		if (!useDepthRaster_ && prim == GE_PRIM_TRIANGLES && StvParticulaCandidato(prim)) {
			CpuClip c;
			c.fmt = dec_->GetDecVtxFmt();
			c.numVerts = numDecodedVerts_;
			StvParticulaRecortar(&c, &vertexCount);
			stvNumVerts = c.numVerts;
			if (renderManager->StvCapaVigente()) StvCapaMedir(c, vertexCount);  // STV_CAPAS_v1
		}
		StvVaryings();

		SoftwareTransformResult result{};
		SoftwareTransformParams params{};
		params.decoded = decoded_;
		params.transformed = transformed_;
		params.transformedExpanded = transformedExpanded_;
		// In Vulkan, we have to force drawing of primitives if !framebufferManager_->UseBufferedRendering() because Vulkan clears
		// do not respect scissor rects.
		params.allowClear = framebufferManager_->UseBufferedRendering();
		params.allowSeparateAlphaClear = false;
		params.everUsedEqualDepth = everUsedEqualDepth_;
		params.clipInfoFlags = clipInfoFlags_;
		params.trianglesReversed = BatchTrianglesReversed();

		// The texture needs to have been applied when running RunSoftwareTransform, however we must not have applied the sampler yet since it takes
		// result.pixelMapped as an input.
		const SoftwareTransformAction action = RunSoftwareTransform(params, prim, dec_->VertexType(), dec_->GetDecVtxFmt(), stvNumVerts, VERTEX_BUFFER_MAX, vertexCount, inds, RemainingIndices(inds), &result);
		StvSomThrough(result, action == SW_CLEAR, prim, decIndex_, vertexCount);  // STV_SOMBRA_RECORTE_v1 (con los indices del juego, antes de expandir)
		// Only here, where we know whether to clear or to draw primitives, should we actually set the current framebuffer! Because that gives use the opportunity
		// to use a "pre-clear" render pass, for high efficiency on tilers.
		if (action == SW_DRAW_INDEXED) {
			// STV_FUSION_LUZ_v1: el multiplicado del cuadro por el buffer de luz se hace en el pase de luz (ver
			// FramebufferManagerCommon::StvFusionarLuz). Aca solo se exige que el draw cubra el framebuffer entero (una
			// tira de rectangulos sin huecos desde 0,0 hasta el ancho y alto PSP del destino).
			if (textureNeedsApply && result.stvCubre && result.stvBboxValido && textureResult.framebuffer) {
				const VirtualFramebuffer *rt = framebufferManager_->GetCurrentRenderVFB();
				if (rt && result.stvBbox[0] <= 0.0f && result.stvBbox[1] <= 0.0f && result.stvBbox[2] >= (float)rt->width && result.stvBbox[3] >= (float)rt->height &&
					framebufferManager_->StvFusionarLuz(textureResult.framebuffer)) {
					// La textura ya se habia enlazado al paso descartado, y las imagenes cambiaron de lugar: se vuelve a aplicar.
					textureResult = textureCache_->ApplyTexture(true);
					lastPipeline_ = nullptr;   // el paso retomado puede tener otro pipeline atado
				}
			}
			if (textureNeedsApply) {
				textureCache_->ApplySampler(textureResult, clipInfoFlags_ & ClipInfoFlags::FlatZ, result.pixelMapped);
				textureCache_->GetVulkanHandles(imageView, sampler);
				if (imageView == VK_NULL_HANDLE)
					imageView = (VkImageView)draw_->GetNativeObject(gstate_c.textureIsArray ? Draw::NativeObject::NULL_IMAGEVIEW_ARRAY : Draw::NativeObject::NULL_IMAGEVIEW);
				if (sampler == VK_NULL_HANDLE)
					sampler = nullSampler_;
				if (gstate_c.dstSquared) {
					gstate_c.Dirty(DIRTY_BLEND_STATE);
				}
			}
			if (!lastPipeline_ || gstate_c.IsDirty(DIRTY_BLEND_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_VERTEXSHADER_STATE | DIRTY_FRAGMENTSHADER_STATE) || prim != lastPrim_) {
				if (prim != lastPrim_ || gstate_c.IsDirty(DIRTY_BLEND_STATE | DIRTY_VIEWPORTSCISSOR_STATE | DIRTY_RASTER_STATE | DIRTY_DEPTHSTENCIL_STATE)) {
					ConvertStateToVulkanKey(*framebufferManager_, shaderManager_, prim, pipelineKey_, dynState_);
				}

				VShaderID vshaderID;
				FShaderID fshaderID;

				shaderManager_->GetShaderIDs(prim, dec_->VertexType(), &vshaderID, &fshaderID, pipelineState_, false, clipInfoFlags_);
				_dbg_assert_msg_(vshaderID.Bit(VS_BIT_USE_HW_TRANSFORM) == false, "Bad vshader ID");
				VulkanPipeline *pipeline = pipelineManager_->GetOrCreatePipeline(renderManager, shaderManager_, pipelineLayout_, pipelineKey_, &dec_->decFmt, vshaderID, fshaderID, false, 0, framebufferManager_->GetMSAALevel(), false);
				if (stvCapas) stvUltimo_ = { pipeline, pipelineKey_, dec_->decFmt, vshaderID, fshaderID, false };  // STV_CAPAS_v1
				if (!pipeline || !pipeline->pipeline) {
					// Already logged, let's bail out.
					ResetAfterSkippedDraw();
					return;
				}
				BindShaderBlendTex();  // This might cause copies so super important to do before BindPipeline.

				if (!renderManager->BindPipeline(pipeline->pipeline, pipeline->pipelineFlags, pipelineLayout_)) {
					ResetAfterSkippedDraw();
					return;
				}
				if (pipeline != lastPipeline_) {
					if (lastPipeline_ && !lastPipeline_->UsesBlendConstant() && pipeline->UsesBlendConstant()) {
						gstate_c.Dirty(DIRTY_BLEND_STATE);
					}
					lastPipeline_ = pipeline;
				}
				ApplyDrawStateLate(renderManager, result.setStencil, result.stencilValue, pipeline->UsesBlendConstant());
				gstate_c.Clean(DIRTY_BLEND_STATE | DIRTY_DEPTHSTENCIL_STATE | DIRTY_RASTER_STATE | DIRTY_VIEWPORTSCISSOR_STATE);
				gstate_c.Dirty(dirtyRequiresRecheck_);
				dirtyRequiresRecheck_ = 0;
				lastPipeline_ = pipeline;
			}

			lastPrim_ = prim;

			dirtyUniforms_ |= shaderManager_->UpdateUniforms(framebufferManager_->UseBufferedRendering(), result.pixelMapped);

			// Even if the first draw is through-mode, make sure we at least have one copy of these uniforms buffered
			UpdateUBOs();

			int descCount = 5;
			int descSetIndex;
			PackedDescriptor *descriptors = renderManager->PushDescriptorSet(descCount, &descSetIndex);
			descriptors[0].image.view = imageView;
			descriptors[0].image.sampler = sampler;
			descriptors[1].image.view = boundSecondary_;
			descriptors[1].image.sampler = samplerSecondaryNearest_;
			descriptors[2].image.view = boundDepal_;
			descriptors[2].image.sampler = (boundDepal_ && boundDepalSmoothed_) ? samplerSecondaryLinear_ : samplerSecondaryNearest_;
			descriptors[3].buffer.buffer = baseBuf;
			descriptors[3].buffer.range = ShaderManagerVulkan::BaseBufferSize();
			descriptors[3].buffer.offset = 0;
			descriptors[4].buffer.buffer = lightBuf;
			descriptors[4].buffer.range = sizeof(UB_VS_Lights);
			descriptors[4].buffer.offset = 0;

			const uint32_t dynamicUBOOffsets[2] = {
				baseUBOOffset, lightUBOOffset,
			};

			VkBuffer vbuf, ibuf;
			u32 vbOffset = (uint32_t)pushVertex_->Push(result.drawBuffer, result.drawVertexCount * sizeof(TransformedVertex), 4, &vbuf);
			u32 ibOffset = (uint32_t)pushIndex_->Push(inds, sizeof(short) * result.drawIndexCount, 4, &ibuf);
			// STV: describir el primer draw del paso y, si es opaco y cubre su caja,
			// avisar al runner (con la caja en pixeles del render target). DESPUES de
			// aplicar la textura: eso puede copiar y re-abrir el pase.
			StvDescribirPrimerDraw(renderManager, (int)prim, numDecodedVerts_, false);
			// STV (area): caja del draw en pixeles del render target, con el offset
			// del RT (framebuffers que arrancan dentro de otro) y 1 px de margen.
			int stvRx1 = 0, stvRy1 = 0, stvRx2 = 0, stvRy2 = 0;
			if (result.stvBboxValido) {
				// La escala sale del framebuffer virtual REAL al que se dibuja. La de
				// gstate_c (curRTRenderWidth/curRTWidth) quedo rancia en algun draw (el
				// relampago): caja de 480 px sin el 3x -> area cortada en 512 = costura.
				const VirtualFramebuffer *stvVfb = framebufferManager_->GetCurrentRenderVFB();
				float exG = gstate_c.curRTWidth ? (float)gstate_c.curRTRenderWidth / gstate_c.curRTWidth : 0.0f;
				float ex = (stvVfb && stvVfb->renderScaleFactor > 0.0f) ? stvVfb->renderScaleFactor : exG;
				float ey = ex;
				{	static int avisos = 0;
					if (avisos < 8 && stvVfb && fabsf(exG - ex) > 0.01f) { avisos++; STV_LOG("STVAREA escala rancia: gstate %.3f (rt %ux%u render %ux%u) vs vfb %.3f", exG, gstate_c.curRTWidth, gstate_c.curRTHeight, gstate_c.curRTRenderWidth, gstate_c.curRTRenderHeight, ex); }
				}
				const int offX = std::max(gstate_c.curRTOffsetX, 0), offY = std::max(gstate_c.curRTOffsetY, 0);   // como ConvertViewportAndScissor (renderX/renderY)
				if (ex > 0.0f) {
					stvRx1 = (int)floorf((result.stvBbox[0] + offX) * ex) - 1;
					stvRy1 = (int)floorf((result.stvBbox[1] + offY) * ey) - 1;
					stvRx2 = (int)ceilf((result.stvBbox[2] + offX) * ex) + 1;
					stvRy2 = (int)ceilf((result.stvBbox[3] + offY) * ey) + 1;
					renderManager->StvAcotarProximoDraw(std::max(0, stvRx1), std::max(0, stvRy1), stvRx2, stvRy2);
				}
			}
			{
				static int stvDc = -2;
				if (stvDc == -2) {
					stvDc = StvPropDef("debug.stv.dcload", -1);
					if (stvDc < 0) stvDc = PSP_CoreParameter().compat.flags().StvPrimerOpaco ? 3 : 0;  // 3 = por la lista del compat.ini
				}
				if (stvDc >= 1 && result.stvCubre && !gstate.isModeClear() && renderManager->StvPasoSinDraws()) {
					// STV_DCLOAD_FIJO_v1 (arco Colin McRae): el blend fijo src*1 + dst*0 (FIXA ffffff, FIXB 000000, suma)
					// es un reemplazo exacto: cuenta como opaco (Colin McRae llena asi su buffer de luz).
					const bool stvBlendReemplazo = gstate.isAlphaBlendEnabled() && gstate.getBlendEq() == GE_BLENDMODE_MUL_AND_ADD &&
						gstate.getBlendFuncA() == GE_SRCBLEND_FIXA && gstate.getFixA() == 0xFFFFFF &&
						gstate.getBlendFuncB() == GE_DSTBLEND_FIXB && gstate.getFixB() == 0x000000;
					bool opaco = (!gstate.isAlphaBlendEnabled() || stvBlendReemplazo)
						&& (!gstate.isAlphaTestEnabled() || gstate.getAlphaTestFunction() == GE_COMP_ALWAYS)
						&& !gstate.isColorTestEnabled()
						&& gstate.getColorMask() == 0
						&& (!gstate.isLogicOpEnabled() || gstate.getLogicOp() == GE_LOGIC_COPY)
						&& (!gstate.isDepthTestEnabled() || gstate.getDepthTestFunction() == GE_COMP_ALWAYS)
						&& (!gstate.isStencilTestEnabled() || gstate.getStencilTestFunction() == GE_COMP_ALWAYS);
					if (opaco) {
						// STV_DCLOAD_FIJO_v1: si el draw escribe el alfa (stencil de la PSP) el color viejo no hace falta
						// (DONT_CARE); si no lo escribe, solo con la lista del compat.ini o dcload>=2 (CLEAR a 0).
						const bool escribeAlfa = !IsStencilTestOutputDisabled() && ReplaceAlphaWithStencilType() != STENCIL_VALUE_KEEP;
						const int aplicar = stvDc >= 2 ? (escribeAlfa ? 1 : 2) : 0;
						renderManager->StvPrimerDrawOpaco(stvRx1 + 1, stvRy1 + 1, stvRx2 - 1, stvRy2 - 1, aplicar);
					}
				}
			}
			if (!StvDrawNulo())  // STV_DRAW_NULO_v1
				renderManager->DrawIndexed(descSetIndex, ARRAY_SIZE(dynamicUBOOffsets), dynamicUBOOffsets, vbuf, vbOffset, ibuf, ibOffset, result.drawIndexCount, 1);
		} else if (action == SW_CLEAR) {
			// Note: we won't get here if the clear is alpha but not color, or color but not alpha.
			bool clearColor = gstate.isClearModeColorMask();
			bool clearAlpha = gstate.isClearModeAlphaMask() || result.stvClearAlpha;  // and stencil (STV: clear por malla)
			bool clearDepth = gstate.isClearModeDepthMask();
			Draw::Aspect mask = Draw::Aspect::NO_BIT;
			// The Clear detection takes care of doing a regular draw instead if separate masking
			// of color and alpha is needed, so we can just treat them as the same.
			if (clearColor || clearAlpha) mask |= Draw::Aspect::COLOR_BIT;
			if (clearDepth) mask |= Draw::Aspect::DEPTH_BIT;
			if (clearAlpha) mask |= Draw::Aspect::STENCIL_BIT;
			// Note that since the alpha channel and the stencil channel are shared on the PSP,
			// when we clear alpha, we also clear stencil to the same value.
			draw_->Clear(mask, result.color, result.depth, result.color >> 24);
			if (gstate_c.Use(GPU_USE_CLEAR_RAM_HACK) && gstate.isClearModeColorMask() && (gstate.isClearModeAlphaMask() || gstate.FrameBufFormat() == GE_FORMAT_565)) {
				int scissorX1 = gstate.getScissorX1();
				int scissorY1 = gstate.getScissorY1();
				int scissorX2 = gstate.getScissorX2() + 1;
				int scissorY2 = gstate.getScissorY2() + 1;
				framebufferManager_->ApplyClearToMemory(scissorX1, scissorY1, scissorX2, scissorY2, result.color);
			}
		}
	}

	StvCapaDespues(renderManager);  // STV_CAPAS_v1

	ResetAfterDrawInline();

	framebufferManager_->SetColorUpdated(gstate_c.skipDrawReason);

	gpuCommon_->NotifyFlush();
}

void DrawEngineVulkan::ResetAfterSkippedDraw() {
	indexGen.Reset();
	numDecodedVerts_ = 0;
	numDrawVerts_ = 0;
	numDrawInds_ = 0;
	vertexCountInDrawCalls_ = 0;
	expandedVertsInDrawCalls_ = 0;
	numVertsToDecode_ = 0;
	decodeIndsCounter_ = 0;
	decodeVertsCounter_ = 0;
	gstate_c.vertexFullAlpha = true;
}

void DrawEngineVulkan::UpdateUBOs() {
	if ((dirtyUniforms_ & DIRTY_BASE_UNIFORMS) || baseBuf == VK_NULL_HANDLE) {
		baseUBOOffset = shaderManager_->PushBaseBuffer(pushUBO_, &baseBuf);
		dirtyUniforms_ &= ~DIRTY_BASE_UNIFORMS;
	}
	if ((dirtyUniforms_ & DIRTY_LIGHT_UNIFORMS) || lightBuf == VK_NULL_HANDLE) {
		lightUBOOffset = shaderManager_->PushLightBuffer(pushUBO_, &lightBuf);
		dirtyUniforms_ &= ~DIRTY_LIGHT_UNIFORMS;
	}
}
