#include <torch/extension.h>

#include <cstdint>

#include "lab/checks.h"

void launch_gaussian_blur(const at::Tensor &image, const at::Tensor &kernel, at::Tensor out,
                          int64_t variant, int64_t reg_outputs);
void launch_gaussian_blur_separable(const at::Tensor &image, const at::Tensor &row,
                                    const at::Tensor &col, at::Tensor out, int64_t variant,
                                    int64_t cluster_blocks);
int64_t max_const_taps();

void gaussian_blur(const at::Tensor &image, const at::Tensor &kernel, at::Tensor out,
                   int64_t variant, int64_t reg_outputs) {
  TORCH_CHECK(variant >= 0 && variant <= 2, "gaussian_blur: invalid variant");
  TORCH_CHECK(reg_outputs == 2 || reg_outputs == 4 || reg_outputs == 8,
              "gaussian_blur: reg_outputs must be 2, 4 or 8");
  for (const auto &t : {image, kernel, out}) {
    lab::check_cuda_matrix(t, "gaussian_blur");
    lab::check_plain(t, "gaussian_blur");
  }
  lab::check_float_dtype(image, "gaussian_blur");
  lab::check_same(out, image, "gaussian_blur");
  TORCH_CHECK(kernel.scalar_type() == image.scalar_type() && kernel.device() == image.device(),
              "gaussian_blur: image and kernel must share dtype and device");
  TORCH_CHECK(image.numel() >= 1, "gaussian_blur: expected H, W >= 1");
  const int64_t kh = kernel.size(0), kw = kernel.size(1);
  TORCH_CHECK(kh >= 1 && kw >= 1 && kh % 2 == 1 && kw % 2 == 1,
              "gaussian_blur: expected odd kernel dimensions KH, KW >= 1");
  lab::check_no_overlap(out, image, "gaussian_blur");
  lab::check_no_overlap(out, kernel, "gaussian_blur");
  launch_gaussian_blur(image, kernel, out, variant, reg_outputs);
}

// Variants 3-7 with the kernel already factored: row (KW,) and col (KH,) FP32 factors on the
// image's device, out = conv2d(image, outer(col, row)).
void gaussian_blur_separable(const at::Tensor &image, const at::Tensor &row, const at::Tensor &col,
                             at::Tensor out, int64_t variant, int64_t cluster_blocks) {
  TORCH_CHECK(variant >= 3 && variant <= 7, "gaussian_blur_separable: invalid variant");
  TORCH_CHECK(cluster_blocks == 2 || (variant == 7 && (cluster_blocks == 4 || cluster_blocks == 8)),
              "gaussian_blur_separable: cluster_blocks must be 2 (or 4 or 8 for persistent)");
  for (const auto &t : {image, out}) {
    lab::check_cuda_matrix(t, "gaussian_blur_separable");
    lab::check_plain(t, "gaussian_blur_separable");
  }
  lab::check_float_dtype(image, "gaussian_blur_separable");
  lab::check_same(out, image, "gaussian_blur_separable");
  TORCH_CHECK(image.numel() >= 1, "gaussian_blur_separable: expected H, W >= 1");
  for (const auto &t : {row, col}) {
    lab::check_cuda_vector(t, "gaussian_blur_separable");
    lab::check_plain(t, "gaussian_blur_separable");
    TORCH_CHECK(t.scalar_type() == at::kFloat && t.device() == image.device(),
                "gaussian_blur_separable: factors must be FP32 on the image's device");
    TORCH_CHECK(t.numel() % 2 == 1, "gaussian_blur_separable: expected odd factor lengths");
    lab::check_no_overlap(out, t, "gaussian_blur_separable");
  }
  lab::check_no_overlap(out, image, "gaussian_blur_separable");
  launch_gaussian_blur_separable(image, row, col, out, variant, cluster_blocks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gaussian_blur", &gaussian_blur, "10 · Gaussian Blur", pybind11::arg("image"),
        pybind11::arg("kernel"), pybind11::arg("out"), pybind11::arg("variant") = 0,
        pybind11::arg("reg_outputs") = 8);
  m.def("gaussian_blur_separable", &gaussian_blur_separable, "10 · Gaussian Blur, factored kernel",
        pybind11::arg("image"), pybind11::arg("row"), pybind11::arg("col"), pybind11::arg("out"),
        pybind11::arg("variant") = 5, pybind11::arg("cluster_blocks") = 2);
  m.def("max_const_taps", &max_const_taps, "cuda_direct_const kernel capacity in taps");
}
