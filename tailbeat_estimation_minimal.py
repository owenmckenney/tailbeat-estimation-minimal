#!/usr/bin/env python3

# run with flag --input to specify whether to use rpi or video filepath

import sys
import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst

import hailo
from hailo_apps.hailo_app_python.core.common.core import get_default_parser
from hailo_apps.hailo_app_python.core.common.buffer_utils import get_caps_from_pad
from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import GStreamerApp, app_callback_class
from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_helper_pipelines import (
    SOURCE_PIPELINE,
    INFERENCE_PIPELINE,
    INFERENCE_PIPELINE_WRAPPER,
    USER_CALLBACK_PIPELINE,
    DISPLAY_PIPELINE,
)

# current script just focuses on the middle keypoint (center of the caudal fin), but this can be changed easily
MID_LANDMARK_IDX = 1  # base=0, mid=1, tip=2


class UserData(app_callback_class):
    def __init__(self):
        super().__init__()


def pose_callback(pad, info, user_data):
    # this callback runs once per frame on the gstreamer buffer as it passes through the pipeline

    buffer = info.get_buffer()
    if buffer is None:
        return Gst.PadProbeReturn.OK

    _, width, height = get_caps_from_pad(pad)
    if width is None or height is None:
        return Gst.PadProbeReturn.OK

    roi = hailo.get_roi_from_buffer(buffer)
    detections = roi.get_objects_typed(hailo.HAILO_DETECTION)

    # find the single best detection (highest confidence) that contains a valid landmark set
    best = None  # (conf, x_px, y_px)

    for det in detections:

        # get landmark objects for this detection (postprocess output)
        lms = det.get_objects_typed(hailo.HAILO_LANDMARKS)
        if not lms:
            continue

        points = lms[0].get_points()

        if not points or MID_LANDMARK_IDX >= len(points):
            continue

        # landmarks are normalized inside the detection bbox, so convert bbox-normalized to full-frame pixels
        bbox = det.get_bbox()
        p = points[MID_LANDMARK_IDX]
        px = int((p.x() * bbox.width() + bbox.xmin()) * width)
        py = int((p.y() * bbox.height() + bbox.ymin()) * height)

        # keep only the most confident detection so the output is one x,y per frame
        conf = float(det.get_confidence())
        if best is None or conf > best[0]:
            best = (conf, px, py)

    if best is not None:
        _, x, y = best

        # output format is "x y z" where z=0 always for now
        print(f"{x} {y} 0")
        sys.stdout.flush()

    return Gst.PadProbeReturn.OK


class TailbeatEstimationApp(GStreamerApp):
    def __init__(self, app_callback, user_data, parser=None):
        parser = get_default_parser() if parser is None else parser
        super().__init__(parser, user_data)

        self.app_callback = app_callback

        # be sure to update these filepaths
        # self.hef_path = "/home/bierfish1/custom-hailo-estimation/hef-models/flow-channel-tail--640x640_quant_hailort_multidevice_1.hef"
        self.hef_path = "/home/bierfish1/custom-hailo-estimation/hef-models/3kpt-nathan--640x640_quant_hailort_multidevice_1/3kpt-nathan--640x640_quant_hailort_multidevice_1.hef"

        self.post_process_so = "/home/bierfish1/custom-hailo-estimation/post-processing/so/libflow_channel_3kpt_postprocess.so"
        self.post_process_function = "filter"

        self.batch_size = 2
        self.video_width = 640
        self.video_height = 640

        self.custom_picamera_config = self.get_custom_picamera_config()
        self.create_pipeline()

    # camera config/running for picam
    def get_custom_picamera_config(self):
        from picamera2 import Picamera2

        with Picamera2() as temp_picam:
            main = {"size": (self.video_width, self.video_height), "format": "RGB888"}
            lores = {"size": (self.video_width, self.video_height), "format": "RGB888"}
            controls = {
                "AwbEnable": False,
                "ExposureTime": 1000,
                "AnalogueGain": 20.0,
            }
            return temp_picam.create_preview_configuration(main=main, lores=lores, controls=controls)

    def get_pipeline_string(self):
        source = SOURCE_PIPELINE(
            video_source=self.video_source,
            video_width=self.video_width,
            video_height=self.video_height,
            frame_rate=self.frame_rate,
            sync=self.sync,
            video_format="RGB",
        )

        infer = INFERENCE_PIPELINE(
            hef_path=self.hef_path,
            post_process_so=self.post_process_so,
            post_function_name=self.post_process_function,
            batch_size=self.batch_size,
        )
        infer_wrap = INFERENCE_PIPELINE_WRAPPER(infer)

        user_cb = USER_CALLBACK_PIPELINE()

        display = DISPLAY_PIPELINE(
            video_sink=self.video_sink,
            sync=self.sync,
            show_fps=self.show_fps,
        )

        return f"{source} ! {infer_wrap} ! {user_cb} ! {display}"

    def run(self):
        # keep picam path (live pipeline): start picamera push thread, then set playing
        if self.source_type == "rpi":
            import threading
            from hailo_apps.hailo_app_python.core.gstreamer.gstreamer_app import picamera_thread

            bus = self.pipeline.get_bus()
            bus.add_signal_watch()
            bus.connect("message", self.bus_call, self.loop)

            if not self.options_menu.disable_callback:
                identity = self.pipeline.get_by_name("identity_callback")
                if identity:
                    pad = identity.get_static_pad("src")
                    pad.add_probe(Gst.PadProbeType.BUFFER, self.app_callback, self.user_data)

            t = threading.Thread(
                target=picamera_thread,
                args=(self.pipeline, self.video_width, self.video_height, self.video_format, self.custom_picamera_config),
                daemon=True,
            )
            self.threads.append(t)
            t.start()

            self.pipeline.set_latency(0)
            self.pipeline.set_state(Gst.State.PLAYING)
            self.loop.run()
        else:
            super().run()


def main():
    Gst.init(None)
    user_data = UserData()
    app = TailbeatEstimationApp(pose_callback, user_data)
    app.run()


if __name__ == "__main__":
    main()