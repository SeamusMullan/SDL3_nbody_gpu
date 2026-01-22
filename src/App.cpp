#include "App.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <SDL3/SDL.h>
#include <glm/glm.hpp>
#include <shaderc/shaderc.hpp>

namespace {
constexpr Uint32 kComputeLocalSizeX = 16;
constexpr Uint32 kComputeLocalSizeY = 16;

struct ComputeUniforms {
    Uint32 width;
    Uint32 height;
    Uint32 seed;
    Uint32 padding;
};

bool ReadFileToString(const std::string &path, std::string &out) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }

    file.seekg(0, std::ios::end);
    const auto size = file.tellg();
    if (size <= 0) {
        return false;
    }
    out.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    file.read(out.data(), static_cast<std::streamsize>(out.size()));
    return true;
}

bool CompileGlslToSpirv(const std::string &source,
                        shaderc_shader_kind kind,
                        const std::string &path,
                        std::vector<Uint32> &outSpirv,
                        std::string &outError) {
    shaderc::Compiler compiler;
    shaderc::CompileOptions options;
    options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_0);
    options.SetSourceLanguage(shaderc_source_language_glsl);

    const auto result = compiler.CompileGlslToSpv(source, kind, path.c_str(), options);
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) {
        outError = result.GetErrorMessage();
        return false;
    }

    outSpirv.assign(result.cbegin(), result.cend());
    return true;
}
} // namespace

App::App(int argc, char **argv): m_window(nullptr, &SDL_DestroyWindow), m_gpuDevice(nullptr, &SDL_DestroyGPUDevice) {
}

App::~App() {
    if (m_sampler) {
        SDL_ReleaseGPUSampler(m_gpuDevice.get(), m_sampler);
        m_sampler = nullptr;
    }

    if (m_graphicsPipeline) {
        SDL_ReleaseGPUGraphicsPipeline(m_gpuDevice.get(), m_graphicsPipeline);
        m_graphicsPipeline = nullptr;
    }

    if (m_computePipeline) {
        SDL_ReleaseGPUComputePipeline(m_gpuDevice.get(), m_computePipeline);
        m_computePipeline = nullptr;
    }

    if (m_vertexShader) {
        SDL_ReleaseGPUShader(m_gpuDevice.get(), m_vertexShader);
        m_vertexShader = nullptr;
    }

    if (m_fragmentShader) {
        SDL_ReleaseGPUShader(m_gpuDevice.get(), m_fragmentShader);
        m_fragmentShader = nullptr;
    }

    if (m_intermediateTexture) {
        SDL_ReleaseGPUTexture(m_gpuDevice.get(), m_intermediateTexture);
        m_intermediateTexture = nullptr;
    }
}

SDL_AppResult App::Init() {
    SDL_SetAppMetadata("Codotaku SDL", "1.0.0", "com.codotaku.codotakusdl");

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to initialize SDL: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    m_window.reset(SDL_CreateWindow("Codotaku SDL", 800, 600, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN));
    if (!m_window) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create window: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    std::vector<std::string> gpuDrivers;

    auto gpuDriverCount = SDL_GetNumGPUDrivers();
    gpuDrivers.reserve(gpuDriverCount);
    for (int i = 0; i < gpuDriverCount; ++i)
        gpuDrivers.emplace_back(SDL_GetGPUDriver(i));

    SDL_Log("Supported GPU drivers:");
    for (auto const &supportedGpuDrivers: gpuDrivers)
        SDL_Log("    %s", supportedGpuDrivers.c_str());

    const std::array<std::string, 0> preferredGpuDrivers{};

    std::string preferredDriver;

    for (const auto &gpuDriver: preferredGpuDrivers) {
        if (std::ranges::find(gpuDrivers, gpuDriver) != gpuDrivers.end()) {
            preferredDriver = gpuDriver;
            SDL_Log("Using preferred GPU driver: %s", preferredDriver.c_str());
            break;
        }
    }

    m_gpuDevice.reset(SDL_CreateGPUDevice(
        SDL_GPU_SHADERFORMAT_SPIRV, true,
        preferredDriver.size() ? preferredDriver.c_str() : nullptr));

    if (!m_gpuDevice) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create GPU device: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    SDL_Log("Selected GPU driver: %s", SDL_GetGPUDeviceDriver(m_gpuDevice.get()));

    if (!SDL_ClaimWindowForGPUDevice(m_gpuDevice.get(), m_window.get())) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to claim window for GPU device: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    SDL_GPUPresentMode presentMode = SDL_GPU_PRESENTMODE_VSYNC;

    if (SDL_WindowSupportsGPUPresentMode(m_gpuDevice.get(), m_window.get(), SDL_GPU_PRESENTMODE_MAILBOX))
        presentMode = SDL_GPU_PRESENTMODE_MAILBOX;

    SDL_SetGPUSwapchainParameters(m_gpuDevice.get(), m_window.get(), SDL_GPU_SWAPCHAINCOMPOSITION_SDR, presentMode);

    if (!SDL_ShowWindow(m_window.get())) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create window: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    int windowWidth = 0;
    int windowHeight = 0;
    SDL_GetWindowSize(m_window.get(), &windowWidth, &windowHeight);

    if (!CreateOrResizeIntermediateTexture(windowWidth, windowHeight)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create intermediate texture");
        return SDL_APP_FAILURE;
    }

    if (!CreatePipelinesAndSampler()) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create GPU pipelines or sampler");
        return SDL_APP_FAILURE;
    }


    return SDL_APP_CONTINUE;
}

SDL_AppResult App::Iterate() {
    if (const auto result = OnUpdate(); result != SDL_APP_CONTINUE)
        return result;
    if (const auto result = OnRender(); result != SDL_APP_CONTINUE)
        return result;
    return SDL_APP_CONTINUE;
}

SDL_AppResult App::Event(const SDL_Event *event) {
    switch (event->type) {
        case SDL_EVENT_QUIT:
            return OnQuit();
        case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
            if (SDL_GetWindowID(m_window.get()) == event->window.windowID)
                return OnQuit();
        default: return SDL_APP_CONTINUE;
    }
}

void App::Quit(SDL_AppResult result) const {
    SDL_WaitForGPUIdle(m_gpuDevice.get());
    SDL_ReleaseWindowFromGPUDevice(m_gpuDevice.get(), m_window.get());
}

SDL_AppResult App::OnQuit() const {
    return SDL_APP_SUCCESS;
}

SDL_AppResult App::OnRender() {
    auto commandBuffer = SDL_AcquireGPUCommandBuffer(m_gpuDevice.get());
    if (!commandBuffer) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to acquire command buffer: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    if (!m_graphicsPipeline || !m_sampler) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Graphics pipeline or sampler not ready");
        return SDL_APP_FAILURE;
    }

    int windowWidth = 0;
    int windowHeight = 0;
    SDL_GetWindowSize(m_window.get(), &windowWidth, &windowHeight);
    if (!CreateOrResizeIntermediateTexture(windowWidth, windowHeight)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to resize intermediate texture");
        return SDL_APP_FAILURE;
    }

    // begin a compute pass

    if (!RenderComputeShaders(commandBuffer)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to render compute shaders");
        return SDL_APP_FAILURE;
    }

    SDL_GPUTexture *swapchainTexture{};
    if (!SDL_WaitAndAcquireGPUSwapchainTexture(commandBuffer, m_window.get(), &swapchainTexture, nullptr, nullptr)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to acquire swapchain texture: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    if (swapchainTexture) {
        const std::array colorTargetInfos{
            SDL_GPUColorTargetInfo{
                .texture = swapchainTexture,
                .clear_color = (SDL_FColor){0.0f, 0.0f, 0.0f, 1.0f},
                .load_op = SDL_GPU_LOADOP_CLEAR,
                .store_op = SDL_GPU_STOREOP_STORE,
            }
        };

        const auto renderPass = SDL_BeginGPURenderPass(commandBuffer, colorTargetInfos.data(), colorTargetInfos.size(), nullptr);
        SDL_BindGPUGraphicsPipeline(renderPass, m_graphicsPipeline);

        const SDL_GPUTextureSamplerBinding samplerBinding{
            .texture = m_intermediateTexture,
            .sampler = m_sampler,
        };
        SDL_BindGPUFragmentSamplers(renderPass, 0, &samplerBinding, 1);
        SDL_DrawGPUPrimitives(renderPass, 3, 1, 0, 0);
        SDL_EndGPURenderPass(renderPass);
    }

    if (!SDL_SubmitGPUCommandBuffer(commandBuffer)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to submit command buffer: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    ++m_frameIndex;
    return SDL_APP_CONTINUE;
}

/**
 * @brief Render using hardcoded compute shaders to an intermediate texture
 * 
 * @param commandBuffer SDL_GPUCommandBuffer to record commands into
 * @param intermediateTexture SDL_GPUStorageTextureReadWriteBinding to write compute shader results into
 * @return true on success
 * @return false on failure 
 */
bool App::RenderComputeShaders(SDL_GPUCommandBuffer *commandBuffer)
{
    if (!m_computePipeline || !m_intermediateTexture) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Compute pipeline or intermediate texture not ready");
        return false;
    }

    const ComputeUniforms uniforms{
        static_cast<Uint32>(m_intermediateWidth),
        static_cast<Uint32>(m_intermediateHeight),
        m_frameIndex,
        0u
    };
    SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(uniforms));

    const SDL_GPUStorageTextureReadWriteBinding storageBinding{
        .texture = m_intermediateTexture,
        .mip_level = 0,
        .layer = 0,
        .cycle = true,
    };

    SDL_GPUComputePass *computePass = SDL_BeginGPUComputePass(commandBuffer, &storageBinding, 1, nullptr, 0);
    if (!computePass) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to begin compute pass: %s", SDL_GetError());
        return false;
    }

    SDL_BindGPUComputePipeline(computePass, m_computePipeline);

    const Uint32 groupCountX = (static_cast<Uint32>(m_intermediateWidth) + kComputeLocalSizeX - 1) / kComputeLocalSizeX;
    const Uint32 groupCountY = (static_cast<Uint32>(m_intermediateHeight) + kComputeLocalSizeY - 1) / kComputeLocalSizeY;
    SDL_DispatchGPUCompute(computePass, groupCountX, groupCountY, 1);

    SDL_EndGPUComputePass(computePass);
    return true;
}

SDL_AppResult App::OnUpdate() {
    return SDL_APP_CONTINUE;
}

bool App::CreateOrResizeIntermediateTexture(int width, int height) {
    if (width <= 0 || height <= 0) {
        return false;
    }

    if (m_intermediateTexture && width == m_intermediateWidth && height == m_intermediateHeight) {
        return true;
    }

    if (m_intermediateTexture) {
        SDL_ReleaseGPUTexture(m_gpuDevice.get(), m_intermediateTexture);
        m_intermediateTexture = nullptr;
    }

    const SDL_GPUTextureCreateInfo textureInfo{
        .type = SDL_GPU_TEXTURETYPE_2D,
        .format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM,
        .usage = static_cast<SDL_GPUTextureUsageFlags>(
            SDL_GPU_TEXTUREUSAGE_SAMPLER | SDL_GPU_TEXTUREUSAGE_COMPUTE_STORAGE_WRITE),
        .width = static_cast<Uint32>(width),
        .height = static_cast<Uint32>(height),
        .layer_count_or_depth = 1,
        .num_levels = 1,
        .sample_count = SDL_GPU_SAMPLECOUNT_1,
        .props = 0,
    };

    m_intermediateTexture = SDL_CreateGPUTexture(m_gpuDevice.get(), &textureInfo);
    if (!m_intermediateTexture) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create intermediate texture: %s", SDL_GetError());
        return false;
    }

    m_intermediateWidth = width;
    m_intermediateHeight = height;
    return true;
}

bool App::CreatePipelinesAndSampler() {
    std::string computeSource;
    std::string vertexSource;
    std::string fragmentSource;
    if (!ReadFileToString("shaders/noise.comp", computeSource) ||
        !ReadFileToString("shaders/fullscreen.vert", vertexSource) ||
        !ReadFileToString("shaders/fullscreen.frag", fragmentSource)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to read shader sources");
        return false;
    }

    std::vector<Uint32> computeSpirv;
    std::vector<Uint32> vertexSpirv;
    std::vector<Uint32> fragmentSpirv;
    std::string compileError;

    if (!CompileGlslToSpirv(computeSource, shaderc_compute_shader, "shaders/noise.comp", computeSpirv, compileError)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Compute shader compile failed: %s", compileError.c_str());
        return false;
    }
    if (!CompileGlslToSpirv(vertexSource, shaderc_vertex_shader, "shaders/fullscreen.vert", vertexSpirv, compileError)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Vertex shader compile failed: %s", compileError.c_str());
        return false;
    }
    if (!CompileGlslToSpirv(fragmentSource, shaderc_fragment_shader, "shaders/fullscreen.frag", fragmentSpirv, compileError)) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Fragment shader compile failed: %s", compileError.c_str());
        return false;
    }

    const SDL_GPUComputePipelineCreateInfo computeInfo{
        .code_size = computeSpirv.size() * sizeof(Uint32),
        .code = reinterpret_cast<const Uint8 *>(computeSpirv.data()),
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 0,
        .num_readwrite_storage_textures = 1,
        .num_readwrite_storage_buffers = 0,
        .num_uniform_buffers = 1,
        .threadcount_x = kComputeLocalSizeX,
        .threadcount_y = kComputeLocalSizeY,
        .threadcount_z = 1,
        .props = 0,
    };

    m_computePipeline = SDL_CreateGPUComputePipeline(m_gpuDevice.get(), &computeInfo);
    if (!m_computePipeline) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create compute pipeline: %s", SDL_GetError());
        return false;
    }

    const SDL_GPUShaderCreateInfo vertexInfo{
        .code_size = vertexSpirv.size() * sizeof(Uint32),
        .code = reinterpret_cast<const Uint8 *>(vertexSpirv.data()),
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = SDL_GPU_SHADERSTAGE_VERTEX,
        .num_samplers = 0,
        .num_storage_textures = 0,
        .num_storage_buffers = 0,
        .num_uniform_buffers = 0,
        .props = 0,
    };

    m_vertexShader = SDL_CreateGPUShader(m_gpuDevice.get(), &vertexInfo);
    if (!m_vertexShader) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create vertex shader: %s", SDL_GetError());
        return false;
    }

    const SDL_GPUShaderCreateInfo fragmentInfo{
        .code_size = fragmentSpirv.size() * sizeof(Uint32),
        .code = reinterpret_cast<const Uint8 *>(fragmentSpirv.data()),
        .entrypoint = "main",
        .format = SDL_GPU_SHADERFORMAT_SPIRV,
        .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
        .num_samplers = 1,
        .num_storage_textures = 0,
        .num_storage_buffers = 0,
        .num_uniform_buffers = 0,
        .props = 0,
    };

    m_fragmentShader = SDL_CreateGPUShader(m_gpuDevice.get(), &fragmentInfo);
    if (!m_fragmentShader) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create fragment shader: %s", SDL_GetError());
        return false;
    }

    const SDL_GPUColorTargetBlendState blendState{
        .src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE,
        .dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO,
        .color_blend_op = SDL_GPU_BLENDOP_ADD,
        .src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE,
        .dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO,
        .alpha_blend_op = SDL_GPU_BLENDOP_ADD,
        .color_write_mask = 0,
        .enable_blend = false,
        .enable_color_write_mask = false,
    };

    const SDL_GPUColorTargetDescription colorTarget{
        .format = SDL_GetGPUSwapchainTextureFormat(m_gpuDevice.get(), m_window.get()),
        .blend_state = blendState,
    };

    const SDL_GPUGraphicsPipelineTargetInfo targetInfo{
        .color_target_descriptions = &colorTarget,
        .num_color_targets = 1,
        .depth_stencil_format = SDL_GPU_TEXTUREFORMAT_INVALID,
        .has_depth_stencil_target = false,
    };

    const SDL_GPUVertexInputState vertexInputState{
        .vertex_buffer_descriptions = nullptr,
        .num_vertex_buffers = 0,
        .vertex_attributes = nullptr,
        .num_vertex_attributes = 0,
    };

    const SDL_GPURasterizerState rasterizerState{
        .fill_mode = SDL_GPU_FILLMODE_FILL,
        .cull_mode = SDL_GPU_CULLMODE_NONE,
        .front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE,
        .depth_bias_constant_factor = 0.0f,
        .depth_bias_clamp = 0.0f,
        .depth_bias_slope_factor = 0.0f,
        .enable_depth_bias = false,
        .enable_depth_clip = true,
    };

    const SDL_GPUMultisampleState multisampleState{
        .sample_count = SDL_GPU_SAMPLECOUNT_1,
        .sample_mask = 0,
        .enable_mask = false,
    };

    const SDL_GPUDepthStencilState depthStencilState{
        .compare_op = SDL_GPU_COMPAREOP_ALWAYS,
        .back_stencil_state = {},
        .front_stencil_state = {},
        .compare_mask = 0,
        .write_mask = 0,
        .enable_depth_test = false,
        .enable_depth_write = false,
        .enable_stencil_test = false,
    };

    const SDL_GPUGraphicsPipelineCreateInfo graphicsInfo{
        .vertex_shader = m_vertexShader,
        .fragment_shader = m_fragmentShader,
        .vertex_input_state = vertexInputState,
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST,
        .rasterizer_state = rasterizerState,
        .multisample_state = multisampleState,
        .depth_stencil_state = depthStencilState,
        .target_info = targetInfo,
        .props = 0,
    };

    m_graphicsPipeline = SDL_CreateGPUGraphicsPipeline(m_gpuDevice.get(), &graphicsInfo);
    if (!m_graphicsPipeline) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create graphics pipeline: %s", SDL_GetError());
        return false;
    }

    const SDL_GPUSamplerCreateInfo samplerInfo{
        .min_filter = SDL_GPU_FILTER_LINEAR,
        .mag_filter = SDL_GPU_FILTER_LINEAR,
        .mipmap_mode = SDL_GPU_SAMPLERMIPMAPMODE_NEAREST,
        .address_mode_u = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .address_mode_v = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .address_mode_w = SDL_GPU_SAMPLERADDRESSMODE_CLAMP_TO_EDGE,
        .mip_lod_bias = 0.0f,
        .max_anisotropy = 1.0f,
        .compare_op = SDL_GPU_COMPAREOP_ALWAYS,
        .min_lod = 0.0f,
        .max_lod = 0.0f,
        .enable_anisotropy = false,
        .enable_compare = false,
        .props = 0,
    };

    m_sampler = SDL_CreateGPUSampler(m_gpuDevice.get(), &samplerInfo);
    if (!m_sampler) {
        SDL_LogError(APP_LOG_CATEGORY_GENERIC, "Failed to create sampler: %s", SDL_GetError());
        return false;
    }

    return true;
}
