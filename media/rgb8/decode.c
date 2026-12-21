/* Narrow memory-only PNG/JPEG boundary. Temporary stb storage never escapes. */
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_MAX_DIMENSIONS 32768
#include "stb_image.h"
#include <moonbit.h>
#include <stdint.h>
#include <string.h>

#ifdef __linux__
#include <dlfcn.h>

/* Still WebP. Check dimensions before allocating a single RGB destination.
   No optional codec symbols are needed when decoding JPEG or PNG. */
static moonbit_bytes_t webp_rgb(moonbit_bytes_t src, size_t len,
                                int32_t limit, int32_t *dims) {
  void *lib = dlopen("libwebp.so.7", RTLD_NOW | RTLD_LOCAL);
  if (!lib) return moonbit_make_bytes(0, 0);
  int (*info)(const uint8_t *, size_t, int *, int *) = dlsym(lib, "WebPGetInfo");
  uint8_t *(*decode)(const uint8_t *, size_t, uint8_t *, size_t, int) =
      dlsym(lib, "WebPDecodeRGBInto");
  int w = 0, h = 0;
  moonbit_bytes_t out = NULL;
  if (info && decode && info(src, len, &w, &h) && w > 0 && h > 0) {
    int64_t pixels = (int64_t)w * h;
    if (pixels > limit || pixels > INT32_MAX / 3) {
      dims[2] = 2;
    } else {
      int32_t size = (int32_t)(pixels * 3);
      out = moonbit_make_bytes(size, 0);
      if (decode(src, len, out, size, w * 3)) {
        dims[0] = w;
        dims[1] = h;
        dims[2] = 0;
      } else {
        moonbit_decref(out);
        out = NULL;
      }
    }
  }
  dlclose(lib);
  return out ? out : moonbit_make_bytes(0, 0);
}
#endif

MOONBIT_FFI_EXPORT moonbit_bytes_t lunaflux_rgb8_decode(
    moonbit_bytes_t encoded, int32_t maximum_pixels, int32_t *dimensions) {
  int width = 0, height = 0, components = 0;
  int length = Moonbit_array_length(encoded);
  dimensions[0] = 0;
  dimensions[1] = 0;
  dimensions[2] = 1;
#ifdef __linux__
  if (length >= 12 && memcmp(encoded, "RIFF", 4) == 0 &&
      memcmp(encoded + 8, "WEBP", 4) == 0)
    return webp_rgb(encoded, (size_t)length, maximum_pixels, dimensions);
#endif
  if (length <= 0 || !stbi_info_from_memory(encoded, length, &width, &height,
                                           &components)) {
    return moonbit_make_bytes(0, 0);
  }
  int64_t pixels = (int64_t)width * (int64_t)height;
  if (width <= 0 || height <= 0 || pixels > maximum_pixels ||
      pixels > INT32_MAX / 3) {
    dimensions[2] = 2;
    return moonbit_make_bytes(0, 0);
  }
  if (stbi_is_16_bit_from_memory(encoded, length)) {
    dimensions[2] = 3;
    return moonbit_make_bytes(0, 0);
  }
  unsigned char *rgb = stbi_load_from_memory(encoded, length, &width, &height,
                                            &components, 3);
  if (rgb == NULL) return moonbit_make_bytes(0, 0);
  int32_t size = (int32_t)(pixels * 3);
  moonbit_bytes_t result = moonbit_make_bytes(size, 0);
  memcpy(result, rgb, (size_t)size);
  stbi_image_free(rgb);
  dimensions[0] = width;
  dimensions[1] = height;
  dimensions[2] = 0;
  return result;
}
