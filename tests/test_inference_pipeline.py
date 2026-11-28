import numpy as np

from app import inference_pipeline, main


def test_stage_resolution_defaults_are_independent():
    assert inference_pipeline.resolve_stage_image_size("container_detector") == 640
    assert inference_pipeline.resolve_stage_image_size("casting_holes") == 1280
    # Dynamic casting-hole model must not be forced back to 640px
    assert inference_pipeline.resolve_stage_image_size("casting_holes", model_image_size=640, dynamic=True) == 1280
    # Explicit override always wins
    assert inference_pipeline.resolve_stage_image_size("casting_holes", override_size=960, model_image_size=1280, dynamic=True) == 960


def test_prepare_onnx_input_uses_centered_letterbox_and_nchw():
    bgr = np.zeros((300, 600, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255  # Pure red in BGR -> channel 0 in RGB

    tensor, scale, pad_x, pad_y = inference_pipeline.prepare_onnx_input(bgr, [1, 3, 640, 640], fallback_size=640)
    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert np.isclose(scale, 640 / 600)
    assert pad_x == 0
    assert pad_y == 160
    # Top padding strip is gray (114 / 255)
    assert np.isclose(tensor[0, 0, 10, 10], 114 / 255.0, atol=1e-4)
    # Center strip is red (1.0 in R channel)
    assert np.isclose(tensor[0, 0, 320, 320], 1.0, atol=1e-4)
    assert np.isclose(tensor[0, 2, 320, 320], 0.0, atol=1e-4)


def test_decode_onnx_output_reverses_letterbox_for_both_formats():
    # Case 1: End-to-end (1, N, 6) with centered padding pad_x=0, pad_y=160, scale=1.0
    raw_e2e = np.array([[[10.0, 170.0, 110.0, 270.0, 0.9, 0.0]]], dtype=np.float32)
    det_e2e = inference_pipeline.decode_onnx_output(raw_e2e, scale=1.0, width=600, height=300, confidence=0.25, pad_x=0, pad_y=160)
    assert det_e2e.shape == (1, 5)
    assert np.allclose(det_e2e[0, :4], [10.0, 10.0, 110.0, 110.0])

    # Case 2: Non-end-to-end (1, 5, anchors): cx=60, cy=210, w=100, h=100 -> [10, 160, 110, 260] before unpadding
    raw_anchor = np.array([[[60.0], [210.0], [100.0], [100.0], [0.85]]], dtype=np.float32)
    det_anchor = inference_pipeline.decode_onnx_output(raw_anchor, scale=1.0, width=600, height=300, confidence=0.25, pad_x=0, pad_y=160)
    assert det_anchor.shape == (1, 5)
    assert np.allclose(det_anchor[0, :4], [10.0, 0.0, 110.0, 100.0])


def test_crop_container_region_clips_safely_at_edges():
    coords = inference_pipeline.crop_container_region(
        2000, 1000, {"x1": 5.0, "y1": 2.0, "x2": 1995.0, "y2": 998.0}, crop_padding=0.04
    )
    assert coords == (0, 0, 2000, 1000)
    assert inference_pipeline.crop_container_region(2000, 1000, {"x1": 10.0, "y1": 10.0, "x2": 10.0, "y2": 10.0}, 0.0) is None


def test_main_reexports_pipeline_helpers():
    assert main.prepare_onnx_input is inference_pipeline.prepare_onnx_input
    assert main.decode_onnx_output is inference_pipeline.decode_onnx_output
