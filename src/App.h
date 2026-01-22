#pragma once
#include <memory>
#include <SDL3/SDL_gpu.h>
#include <SDL3/SDL_init.h>
#include <SDL3/SDL_log.h>

class App {
public:
    App(int argc, char **argv);
    ~App();

    SDL_AppResult Init();

    SDL_AppResult Iterate();

    SDL_AppResult Event(const SDL_Event *event);

    void Quit(SDL_AppResult result) const;

    enum AppLogCategory {
        APP_LOG_CATEGORY_GENERIC = SDL_LOG_CATEGORY_CUSTOM,
    };

private:
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> m_window;
    std::unique_ptr<SDL_GPUDevice, decltype(&SDL_DestroyGPUDevice)> m_gpuDevice;

    SDL_AppResult OnQuit() const;

    SDL_AppResult OnRender();

    SDL_AppResult OnUpdate();

    bool RenderComputeShaders(SDL_GPUCommandBuffer *commandBuffer);

    bool CreateOrResizeIntermediateTexture(int width, int height);
    bool CreatePipelinesAndSampler();

    SDL_GPUTexture *m_intermediateTexture{};
    SDL_GPUComputePipeline *m_computePipeline{};
    SDL_GPUGraphicsPipeline *m_graphicsPipeline{};
    SDL_GPUShader *m_vertexShader{};
    SDL_GPUShader *m_fragmentShader{};
    SDL_GPUSampler *m_sampler{};
    int m_intermediateWidth{};
    int m_intermediateHeight{};
    Uint32 m_frameIndex{};
};
