
#include <stdint.h>
#include <stddef.h>
#include <omp.h>

void normalize_image(
    const uint8_t *input,
    float *output,
    int width,
    int height,
    int threads
) {
    size_t n = (size_t)width * height;

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (size_t i = 0; i < n; i++) {
        output[i] = input[i] / 255.0f;
    }
}

void gaussian_filter(
    const float *input,
    float *output,
    int width,
    int height,
    int threads
) {
    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            size_t index = (size_t)y * width + x;

            if (y == 0 || y == height - 1 ||
                x == 0 || x == width - 1) {

                output[index] = input[index];
                continue;
            }

            float sum = 0.0f;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {

                    size_t neighbor =
                        (size_t)(y + ky) * width + (x + kx);

                    sum += input[neighbor] *
                           kernel[ky + 1][kx + 1];
                }
            }

            output[index] = sum / 16.0f;
        }
    }
}

int get_actual_threads(int requested_threads) {
    int actual_threads = 0;

    #pragma omp parallel num_threads(requested_threads)
    {
        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
        }
    }

    return actual_threads;
}
