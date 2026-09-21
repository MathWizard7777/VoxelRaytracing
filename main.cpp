#include <SDL3/SDL.h>
#include <vector>

constexpr float pi = 3.141592653589;

constexpr int SCREEN_WIDTH = 640;
constexpr int SCREEN_HEIGHT = 480;
constexpr int FRAME_RATE_CAP = 240;

constexpr int MAX_BOUNCE_DEPTH = 4;

constexpr float taa_gamma = 0.05f;

uint32_t state = 7777;

inline float xor_rand(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return (state & 0xFFFFFF) / 16777216.0f; 
}

template<typename DataType>
struct vec3 {
    DataType x;
    DataType y;
    DataType z;

    vec3() {}
    vec3(DataType x, DataType y, DataType z) : x(x), y(y), z(z) {}

    vec3 operator+ (const vec3& o) const { 
        return vec3(x + o.x, y + o.y, z + o.z); 
    }

    vec3 operator- (const vec3& o) const { 
        return vec3(x - o.x, y - o.y, z - o.z); 
    }

    vec3 operator* (const vec3& o) const { 
        return vec3(x * o.x, y * o.y, z * o.z); 
    }

    vec3 operator* (const DataType& o) const { 
        return vec3(x * o, y * o, z * o); 
    }

    vec3& operator*=(const vec3& o) {
        x *= o.x;
        y *= o.y;
        z *= o.z;
        return *this;
    }

    vec3 operator/ (const vec3& o) const { 
        return vec3(x / o.x, y / o.y, z / o.z); 
    }

    vec3 operator/ (const DataType& o) const { 
        return vec3(x / o, y / o, z / o); 
    }

    float dot (const vec3& o) const { 
        return (x * o.x + y * o.y + z * o.z); 
    }

    void normalize () {
        float len = std::sqrt(std::pow(x, 2) + std::pow(y, 2) + std::pow(z, 2));

        x /= len;
        y /= len;
        z /= len;
    }

    vec3 get_normal () {
        float len = std::sqrt(std::pow(x, 2) + std::pow(y, 2) + std::pow(z, 2));
        return vec3(x / len, y / len, z / len);
    }
};

typedef vec3<float> vec3f;
typedef vec3<int> vec3i;

struct Ray {
    vec3f o;
    vec3f d;

    Ray () {}
    Ray (vec3f o, vec3f d) : o(o), d(d) {}

    vec3f operator()(const float& t) {
        return o + d * t;
    }
};

struct Camera {
    vec3f pos;
    vec3f dir;
    float rot;
    float fov;
    float near_plane_dist;

    Camera (vec3f pos, vec3f dir, float rot, float fov, float near_plane_dist) : pos(pos), dir(dir), rot(rot), fov(fov), near_plane_dist(near_plane_dist) {
        build_consts();
    }

    void rebuild () {
        build_consts();
    }

    Ray get_ray (int x_screen, int y_screen) {
        vec3f ray_direction = near_plane_origin_center + near_plane_i * x_screen + near_plane_j * y_screen - pos;
        return Ray(pos, ray_direction.get_normal());
    }

private:
    float near_plane_width;
    float near_plane_height;
    vec3f near_plane_origin;
    vec3f near_plane_origin_center;
    vec3f near_plane_i;
    vec3f near_plane_j;

    void build_consts () {
        near_plane_width = std::tanf(fov / 2) * near_plane_dist * 2;
        near_plane_height = near_plane_width * (float)SCREEN_HEIGHT / (float)SCREEN_WIDTH;

        vec3f forward = dir.get_normal();
        vec3f right = (std::abs(forward.y) < 0.999f)
            ? vec3f(forward.z, 0, -forward.x).get_normal()
            : vec3f(1, 0, 0);
        vec3f down(
            right.y * forward.z - right.z * forward.y,
            right.z * forward.x - right.x * forward.z,
            right.x * forward.y - right.y * forward.x
        );

        vec3f near_plane_center = pos + forward * near_plane_dist;

        near_plane_i = (right * std::cosf(rot) - down * std::sinf(rot)) * near_plane_width / SCREEN_WIDTH;
        near_plane_j = (right * std::sinf(rot) + down * std::cosf(rot)) * near_plane_height / SCREEN_HEIGHT;

        near_plane_origin = near_plane_center + (near_plane_i * SCREEN_WIDTH / -2) + (near_plane_j * SCREEN_HEIGHT / -2);
        near_plane_origin_center = near_plane_origin + near_plane_i / 2 + near_plane_j / 2;
    }
};

struct HitInfo {
    vec3f col;
    float t;
    Ray norm;

    HitInfo (float t, Ray norm, vec3f col) : t(t), norm(norm), col(col) {}
};

struct VoxelData {
    vec3f emission;
    vec3f albedo;
};

template<int x, int y, int z>
struct Chunk {
    VoxelData voxels[x * y * z];
    vec3i pos;

    Chunk (vec3i pos) : pos(pos) {}

    HitInfo hit (Ray r) {
        auto slab = [](float origin, float direction, float min_bound, float max_bound, float& t_min, float& t_max) {
            if (direction == 0) {
                if (origin < min_bound || origin > max_bound) return false;
                t_min = -INFINITY;
                t_max = INFINITY;
            } else {
                float t1 = (min_bound - origin) / direction;
                float t2 = (max_bound - origin) / direction;
                t_min = std::min(t1, t2);
                t_max = std::max(t1, t2);
            }
            return true;
        };

        float t_xmin, t_xmax;
        float t_ymin, t_ymax;
        float t_zmin, t_zmax;
        if (
            !slab(r.o.x, r.d.x, (float)pos.x, (float)pos.x + (float)x, t_xmin, t_xmax) ||
            !slab(r.o.y, r.d.y, (float)pos.y, (float)pos.y + (float)y, t_ymin, t_ymax) ||
            !slab(r.o.z, r.d.z, (float)pos.z, (float)pos.z + (float)z, t_zmin, t_zmax)
        ) {
            return HitInfo(-1, Ray(), vec3f(0, 0, 0));
        }

        float t_entry = std::max(std::max(t_xmin, t_ymin), t_zmin);
        float t_exit = std::min(std::min(t_xmax, t_ymax), t_zmax);

        if (t_entry > t_exit) {
            return HitInfo(-1, Ray(), vec3f(0, 0, 0));
        }
        if (t_exit < 0) {
            return HitInfo(-1, Ray(), vec3f(0, 0, 0));
        }

        float t_hit = (t_entry >= 0) ? t_entry : t_exit;

        vec3f normal;
        if (t_hit == t_xmin)      normal = vec3f((r.d.x > 0) ? -1 : 1, 0, 0);
        else if (t_hit == t_xmax) normal = vec3f((r.d.x > 0) ? 1 : -1, 0, 0);
        else if (t_hit == t_ymin) normal = vec3f(0, (r.d.y > 0) ? -1 : 1, 0);
        else if (t_hit == t_ymax) normal = vec3f(0, (r.d.y > 0) ? 1 : -1, 0);
        else if (t_hit == t_zmin) normal = vec3f(0, 0, (r.d.z > 0) ? -1 : 1);
        else                      normal = vec3f(0, 0, (r.d.z > 0) ? 1 : -1);

        float r1 = xor_rand(state);
        float r2 = xor_rand(state);

        float phi = pi * 2.0f * r1;
        float sqrtr = std::sqrt(r2);

        float local_x = std::cos(phi) * sqrtr;
        float local_y = std::sin(phi) * sqrtr;
        float local_z = std::sqrt(1.0f - r2);

        vec3f T, B;
        if (normal.z < -0.9999999f) {
            T = vec3f(0.0f, -1.0f, 0.0f);
            B = vec3f(-1.0f, 0.0f, 0.0f);
        } else {
            float a = 1.0f / (1.0f + normal.z);
            float b = -normal.x * normal.y * a;
            T = vec3f(1.0f - normal.x * normal.x * a, b, -normal.x);
            B = vec3f(b, 1.0f - normal.y * normal.y * a, -normal.y);
        }

        return HitInfo(
            t_hit,
            Ray(
                r(t_hit),
                vec3f(
                    T.x * local_x + B.x * local_y + normal.x * local_z,
                    T.y * local_x + B.y * local_y + normal.y * local_z,
                    T.z * local_x + B.z * local_y + normal.z * local_z
                )
            ),
            vec3f(0.5, 0.5, 0.5)
        );
    }
};

int main(int argc, char* argv[]) {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        SDL_Log("SDL_Init Error: %s", SDL_GetError());
        return 1;
    }

    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;

    if (!SDL_CreateWindowAndRenderer("SDL3 Direct Pixel Manipulation", SCREEN_WIDTH, SCREEN_HEIGHT, 0, &window, &renderer)) {
        SDL_Log("Window/Renderer Creation Error: %s", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    SDL_Texture* screenTexture = SDL_CreateTexture(
        renderer, 
        SDL_PIXELFORMAT_RGBA8888,
        SDL_TEXTUREACCESS_STREAMING,
        SCREEN_WIDTH, SCREEN_HEIGHT
    );

    if (!screenTexture) {
        SDL_Log("Texture Creation Error: %s", SDL_GetError());
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    std::vector<uint32_t> localFramebuffer(SCREEN_WIDTH * SCREEN_HEIGHT, 0x000000FF);

    Camera cam(
        vec3f(0, 2, 0),
        vec3f(0, 0, 1),
        0,
        pi / 2,
        1
    );

    vec3f ypr(0, 0, 0);

    Chunk<1, 1, 1> chks[2] = {
        Chunk<1, 1, 1>(vec3i(0, 0, 2)),
        Chunk<1, 1, 1>(vec3i(1, -1, 2))
    };

    bool isRunning = true;
    SDL_Event event;
    Uint64 fpsTimer = SDL_GetTicksNS();
    int framesRendered = 0;
    float displayedFPS = 0;

    while (isRunning) {
        Uint64 frameStart = SDL_GetTicksNS();

        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT) {
                isRunning = false;
            }
        }

        const bool* keyStates = SDL_GetKeyboardState(nullptr);
        if (keyStates[SDL_SCANCODE_ESCAPE]) isRunning = false; // Graceful escape
        if (keyStates[SDL_SCANCODE_LEFT])  ypr.x -= 0.02;
        if (keyStates[SDL_SCANCODE_RIGHT]) ypr.x += 0.02;
        if (keyStates[SDL_SCANCODE_UP])    ypr.y += 0.02;
        if (keyStates[SDL_SCANCODE_DOWN])  ypr.y -= 0.02;

        if (keyStates[SDL_SCANCODE_W])  cam.pos.z += 0.02;
        if (keyStates[SDL_SCANCODE_S])  cam.pos.z -= 0.02;
        if (keyStates[SDL_SCANCODE_A])  cam.pos.x -= 0.02;
        if (keyStates[SDL_SCANCODE_D])  cam.pos.x += 0.02;

        cam.dir.x = std::cosf(ypr.y) * std::sinf(ypr.x);
        cam.dir.y = -std::sinf(ypr.y);
        cam.dir.z = std::cosf(ypr.x) * std::cosf(ypr.y);

        cam.dir.normalize();
        cam.rebuild();

        for (int y = 0; y < SCREEN_HEIGHT; ++y) {
            for (int x = 0; x < SCREEN_WIDTH; ++x) {
                Ray ray = cam.get_ray(x, y);
                vec3f col(5, 5, 5);

                int depth = 0;
                while (depth < MAX_BOUNCE_DEPTH) {
                    HitInfo info = HitInfo(-1010101, Ray(), vec3f(0, 0, 0));
                    for (Chunk<1, 1, 1> chk : chks) {
                        HitInfo next = chk.hit(ray);
                        if (next.t > 0.00001f && (next.t < info.t || info.t == -1010101)) {
                            info = next;
                        }
                    }
                    if (info.t < 0.00001f) {
                        if (ray.d.y > 0.9f) {
                            col *= vec3f(2, 2, 2);
                            break;
                        }
                        // col *= vec3f(0.3f, 0.4f, 0.5f);
                        col *= vec3f(0, 0, 0);
                        break;
                    }

                    ray = info.norm;
                    col *= info.col;
                    depth ++;
                }
                int prev_r = localFramebuffer[y * SCREEN_WIDTH + x] >> 24;
                int prev_g = localFramebuffer[y * SCREEN_WIDTH + x] >> 16 & 0xFF;
                int prev_b = localFramebuffer[y * SCREEN_WIDTH + x] >> 8 & 0xFF;

                uint8_t r = (uint8_t)(col.x * 255.0f * taa_gamma + prev_r * (1.0f - taa_gamma));
                uint8_t g = (uint8_t)(col.y * 255.0f * taa_gamma + prev_g * (1.0f - taa_gamma));
                uint8_t b = (uint8_t)(col.z * 255.0f * taa_gamma + prev_b * (1.0f - taa_gamma));
                uint8_t a = 255;

                uint32_t pixelColor = (r << 24) | (g << 16) | (b << 8) | a;
                localFramebuffer[y * SCREEN_WIDTH + x] = pixelColor;
            }
        }


        // --- PART C: REFRESHING THE DISPLAY ---
        // Wipe whatever the GPU renderer drew last frame
        SDL_RenderClear(renderer);

        // Upload our calculated RAM pixels straight to the GPU texture memory
        // The pitch is width * bytes-per-pixel (640 * 4 = 2560)
        SDL_UpdateTexture(screenTexture, nullptr, localFramebuffer.data(), SCREEN_WIDTH * sizeof(uint32_t));

        // Stretch/copy the streaming texture seamlessly across the canvas
        SDL_RenderTexture(renderer, screenTexture, nullptr, nullptr);

        // Draw the current FPS over the rendered frame.
        SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
        SDL_RenderDebugTextFormat(renderer, 4, 4, "FPS: %.1f", displayedFPS);

        // Push the fully drawn canvas right to the monitor screen
        SDL_RenderPresent(renderer);

        if (FRAME_RATE_CAP > 0) {
            Uint64 targetFrameTime = 1000000000ULL / FRAME_RATE_CAP;
            Uint64 frameTime = SDL_GetTicksNS() - frameStart;
            if (frameTime < targetFrameTime) {
                SDL_DelayPrecise(targetFrameTime - frameTime);
            }
        }

        ++framesRendered;
        Uint64 fpsNow = SDL_GetTicksNS();
        Uint64 fpsElapsed = fpsNow - fpsTimer;
        if (fpsElapsed >= 1000000000ULL) {
            displayedFPS = (float)framesRendered * 1000000000.0f / (float)fpsElapsed;
            framesRendered = 0;
            fpsTimer = fpsNow;
        }
    }

    // 4. RESOURCE CLEANUP
    SDL_DestroyTexture(screenTexture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
