"""The data-only review path must not create previews or videos."""
import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from wuji_teleop.demo import wrist_multisensor_review as review


class DataOnlyReviewTest(unittest.TestCase):
    def test_single_hand_numerical_review_without_rendering(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            (root/'processed').mkdir()
            (root/'report.json').write_text(json.dumps({'selected_sides': ['left']}))
            for name in ('synced', 'fusion_rgb_left', 'fusion_left'):
                np.savez(root/'processed'/f'{name}.npz', frame=[1])
            audit = stack.enter_context(patch('wuji_teleop.demo.wrist_pose_quality.audit'))
            save = stack.enter_context(patch.object(review, 'save_reference_trajectory'))
            metrics = stack.enter_context(patch.object(review, 'metric_summary', return_value={}))
            heldout = stack.enter_context(patch.object(review, 'heldout_depth_metrics', return_value={}))
            previews = [stack.enter_context(patch.object(review, name)) for name in
                        ('plots', 'render', 'render_overlay_only')]
            stack.enter_context(patch('sys.argv', ['review', str(root), '--no-render']))
            review.main()
            audit.assert_called_once_with(root)
            save.assert_called_once()
            metrics.assert_called_once()
            heldout.assert_called_once()
            for preview in previews:
                preview.assert_not_called()

    def test_single_panel_preview_needs_no_previous_take_or_video_encoder(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            root = Path(directory)
            (root/'stereo/left').mkdir(parents=True)
            rgb = np.zeros((480, 640, 3), np.uint8)
            cv2.imwrite(str(root/'stereo/left/000817.jpg'), rgb)
            panel = stack.enter_context(patch.object(review, 'mesh_panel', return_value=rgb))
            encoder = stack.enter_context(patch.object(review, 'ffmpeg_executable'))
            model = {'valid': np.array([True])}
            review.render(root, {'frame': np.array([817])}, {'fusion': {'left': model}}, preview_only=True)
            panel.assert_called_once()
            encoder.assert_not_called()
            self.assertTrue((root/'overlay_000817.jpg').is_file())
            self.assertTrue((root/'contact_sheet.jpg').is_file())
            self.assertFalse((root/'glove_overlay.mp4').exists())
