from __future__ import annotations

import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QLabel,
        QMainWindow,
        QSizePolicy,
    )
    from src.config import load_config
    from ui.qt.activity_feed import ActivityFeed
    from ui.qt.appearance_log_page import AppearanceLogPage
    from ui.qt.gallery_page import GalleryTableModel
    from ui.qt.main_window import QtMainWindow
    from ui.qt.models import ActivityEventDTO, AppearanceLogRecordDTO, GalleryRecordDTO
    from ui.qt.runtime_worker import RuntimeWorker
    from ui.qt.widgets.video_canvas import CanvasTransform, VideoCanvas
    QT_AVAILABLE = True
except ImportError:
    QT_AVAILABLE = False


@unittest.skipUnless(QT_AVAILABLE, "PyQt6 is an optional UI dependency")
class QtMVP10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_letterbox_source_mapping(self) -> None:
        transform = CanvasTransform(1920, 1080, 1000, 1000, 1000 / 1920, 0, 218.75)
        point = transform.source_to_widget(960, 540)
        self.assertAlmostEqual(point[0], 500)
        self.assertAlmostEqual(point[1], 500)
        self.assertEqual(transform.widget_roi_to_source(QRectF(250, 375, 500, 250), (1080, 1920, 3)), (480, 300, 1440, 780))

    def test_horizontal_letterbox_is_centered_and_round_trips(self) -> None:
        transform = CanvasTransform(1024, 768, 1600, 600, 600 / 768, 400, 0)
        self.assertAlmostEqual(transform.offset_x, 400)
        self.assertAlmostEqual(transform.offset_y, 0)
        roi = (100, 120, 700, 620)
        widget_roi = transform.source_roi_to_widget(roi)
        self.assertEqual(
            transform.widget_roi_to_source(widget_roi, (768, 1024, 3)),
            roi,
        )

    def test_gallery_model_has_plate_column_and_placeholder(self) -> None:
        model = GalleryTableModel()
        model.set_records(
            (
                GalleryRecordDTO("person", 1, "P001", None),
                GalleryRecordDTO("vehicle", 1, "V001", None, "粤B12345"),
            )
        )
        self.assertEqual(model.columnCount(), 6)
        self.assertEqual(model.data(model.index(0, 0)), "P001")
        self.assertEqual(model.data(model.index(0, 1)), "\u65e0\u5feb\u7167")
        self.assertEqual(model.data(model.index(0, 2)), "\u2014")
        self.assertEqual(model.data(model.index(0, 3)), "\u672a\u77e5")
        self.assertEqual(model.data(model.index(0, 4)), "\u5426")
        self.assertEqual(model.data(model.index(0, 5)), "\u5220\u9664")
        self.assertEqual(
            model.data(model.index(0, 4), Qt.ItemDataRole.CheckStateRole),
            Qt.CheckState.Unchecked,
        )
        self.assertTrue(
            model.setData(
                model.index(0, 4),
                Qt.CheckState.Checked,
                Qt.ItemDataRole.CheckStateRole,
            )
        )
        self.assertEqual(model.data(model.index(0, 4)), "\u662f")
        self.assertTrue(
            model.setData(
                model.index(0, 4),
                Qt.CheckState.Unchecked,
                Qt.ItemDataRole.CheckStateRole,
            )
        )
        self.assertEqual(model.data(model.index(0, 4)), "\u5426")
        model.set_records((GalleryRecordDTO("vehicle", 1, "V001", None),))
        self.assertEqual(model.data(model.index(0, 2)), "NULL")

    def test_canvas_is_widget_and_preserves_source_copy(self) -> None:
        import numpy as np

        canvas = VideoCanvas()
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        canvas.resize(1000, 1000)
        canvas.set_frame(frame)
        self.assertEqual(canvas.source_frame.shape, frame.shape)
        self.assertIsNotNone(canvas.transform)
        self.assertEqual(canvas.transform.offset_x, 0.0)
        self.assertEqual(canvas.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Expanding)
        self.assertEqual(canvas.sizePolicy().verticalPolicy(), QSizePolicy.Policy.Expanding)

    def test_formal_window_has_one_qmainwindow_and_split_window_controls(self) -> None:
        window = QtMainWindow(load_config("config/config.yaml"), start_worker=False)
        self.assertIsInstance(window, QMainWindow)
        self.assertEqual(
            [
                button.text()
                for button in (
                    window.select_button,
                    window.remove_button,
                    window.database_button,
                    window.minimize_button,
                    window.quit_button,
                )
            ],
            ["\u6846\u9009", "\u64a4\u9500", "\u6570\u636e\u5e93", "\u6700\u5c0f\u5316", "\u9000\u51fa"],
        )
        self.assertEqual(window.stack.count(), 3)
        self.assertEqual(window.select_button.font().pointSize(), 17)
        self.assertGreaterEqual(window.select_button.minimumHeight(), 56)
        self.assertEqual(window.minimize_button.font().pointSize(), 17)
        self.assertGreaterEqual(window.minimize_button.minimumHeight(), 56)
        window.resize(1024, 768)
        window.show()
        self.app.processEvents()
        button_widths = [
            button.width()
            for button in (
                window.select_button,
                window.remove_button,
                window.database_button,
                window.minimize_button,
                window.quit_button,
            )
        ]
        self.assertLessEqual(max(button_widths) - min(button_widths), 2)
        self.assertLess(window.activity_feed.width(), 320)
        self.assertGreater(window.video_canvas.width(), window.activity_feed.width())
        shutdown_requests = []
        window.shutdownRequested.connect(lambda: shutdown_requests.append(True))
        window.minimize_button.click()
        self.assertEqual(shutdown_requests, [])
        self.assertNotIn("keyPressEvent", QtMainWindow.__dict__)
        self.assertNotIn("keyPressEvent", VideoCanvas.__dict__)
        window._shutdown_requested = True
        window.close()

    def test_edit_buttons_toggle_and_modes_are_mutually_exclusive(self) -> None:
        window = QtMainWindow(load_config("config/config.yaml"), start_worker=False)
        window._edit_started("select")
        self.assertEqual(window._edit_mode, "select")
        self.assertTrue(window.select_button.isChecked())
        self.assertEqual(window.select_button.text(), "\u5b8c\u6210\u6846\u9009")
        self.assertFalse(window.remove_button.isEnabled())
        self.assertFalse(window.database_button.isEnabled())
        self.assertTrue(window.minimize_button.isEnabled())
        self.assertTrue(window.quit_button.isEnabled())

        finish_requests = []
        window.finishEditRequested.connect(lambda: finish_requests.append(True))
        window._toggle_edit("select")
        self.assertEqual(finish_requests, [True])

        window._edit_finished()
        window._edit_started("remove")
        self.assertTrue(window.remove_button.isChecked())
        self.assertEqual(window.remove_button.text(), "\u5b8c\u6210\u64a4\u9500")
        self.assertFalse(window.select_button.isEnabled())
        self.assertFalse(window.database_button.isEnabled())
        self.assertTrue(window.minimize_button.isEnabled())
        self.assertTrue(window.quit_button.isEnabled())
        window._edit_finished()
        self.assertEqual(window._edit_mode, None)
        self.assertTrue(window.select_button.isEnabled())
        self.assertTrue(window.remove_button.isEnabled())
        self.assertTrue(window.database_button.isEnabled())
        self.assertTrue(window.minimize_button.isEnabled())
        self.assertTrue(window.quit_button.isEnabled())
        window._shutdown_requested = True
        window.close()

    def test_pending_save_decision_blocks_edit_finish(self) -> None:
        window = QtMainWindow(load_config("config/config.yaml"), start_worker=False)
        window._edit_started("select")
        window._popup = object()
        finish_requests = []
        window.finishEditRequested.connect(lambda: finish_requests.append(True))
        window._toggle_edit("select")
        self.assertEqual(finish_requests, [])
        self.assertTrue(window.select_button.isChecked())
        self.assertIn("\u4fdd\u5b58\u76ee\u6807", window.status_label.text())
        window._popup = None
        window._edit_finished()
        window._shutdown_requested = True
        window.close()

    def test_gallery_table_uses_full_width_and_mouse_multi_selection(self) -> None:
        from PyQt6.QtWidgets import QHeaderView
        from ui.qt.gallery_page import GalleryPage

        page = GalleryPage()
        self.assertTrue(hasattr(page, "import_button"))
        self.assertTrue(hasattr(page, "appearance_log_button"))
        self.assertEqual(page.import_button.font().pointSize(), 18)
        self.assertGreaterEqual(page.import_button.minimumHeight(), 60)
        requested_domains = []
        page.importRequested.connect(requested_domains.append)
        page.import_button.click()
        page.set_domain("vehicle")
        page.import_button.click()
        self.assertEqual(requested_domains, ["person", "vehicle"])
        page.resize(1200, 800)
        page.show()
        self.app.processEvents()
        header = page.table.horizontalHeader()
        self.assertTrue(
            all(
                header.sectionResizeMode(column) == QHeaderView.ResizeMode.Stretch
                for column in range(6)
            )
        )
        self.assertGreaterEqual(page.table.font().pointSize(), 18)
        self.assertGreaterEqual(page.table.horizontalHeader().font().pointSize(), 18)
        page._toggle_batch()
        self.assertEqual(page.table.selectionMode(), QAbstractItemView.SelectionMode.MultiSelection)
        page.close()

    def test_appearance_log_page_is_read_only_and_newest_first(self) -> None:
        page = AppearanceLogPage()
        self.assertTrue(hasattr(page, "export_button"))
        page.set_records(
            (
                AppearanceLogRecordDTO(
                    event_id=1,
                    event_time="2026-11-17 16:20:31",
                    domain="person",
                    identity_id=1,
                    display_id="P001",
                    event_type="recognition",
                    similarity=0.91234,
                    source_label="Camera 0",
                ),
                AppearanceLogRecordDTO(
                    event_id=2,
                    event_time="2026-11-17 16:31:02",
                    domain="vehicle",
                    identity_id=2,
                    display_id="V002",
                    event_type="recovery",
                    plate_number="\u7ca4B12345",
                    similarity=0.93456,
                    source_label="Camera 0",
                ),
            )
        )
        self.assertEqual(page.model.rowCount(), 2)
        self.assertEqual(page.model.data(page.model.index(0, 2)), "V002")
        self.assertEqual(page.model.data(page.model.index(0, 1)), "\u8f66\u8f86")
        self.assertEqual(page.model.data(page.model.index(0, 3)), "\u6062\u590d")
        self.assertEqual(page.model.data(page.model.index(0, 4)), "\u7ca4B12345")
        self.assertEqual(page.model.data(page.model.index(1, 1)), "\u4eba\u5458")
        self.assertEqual(page.model.data(page.model.index(1, 3)), "\u8bc6\u522b")
        self.assertEqual(page.model.data(page.model.index(1, 4)), "\u2014")

        refreshes = []
        exports = []
        backs = []
        page.refreshRequested.connect(lambda: refreshes.append(True))
        page.exportRequested.connect(lambda: exports.append(True))
        page.backRequested.connect(lambda: backs.append(True))
        page.export_button.click()
        page.refresh_button.click()
        page.back_button.click()
        self.assertEqual(exports, [True])
        self.assertEqual(refreshes, [True])
        self.assertEqual(backs, [True])
        page.close()

    def test_activity_feed_is_bounded_newest_first_and_not_persistent(self) -> None:
        feed = ActivityFeed(max_events=3)
        self.assertEqual(feed.minimumWidth(), 220)
        self.assertEqual(feed.maximumWidth(), 400)
        self.assertEqual(feed.set_responsive_width(1024), 256)
        self.assertEqual(feed.width(), 256)
        for index in range(4):
            feed.add_event(
                ActivityEventDTO(
                    sequence_id=index,
                    event_time=f"2026-01-01 12:00:0{index}",
                    domain="person",
                    identity_id=index,
                    display_id=f"P{index:03d}",
                    event_type="recognition",
                )
            )
        self.assertEqual(
            [event.display_id for event in feed.events],
            ["P003", "P002", "P001"],
        )
        self.assertNotEqual(
            feed.scroll_area.verticalScrollBarPolicy(),
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        new_feed = ActivityFeed(max_events=3)
        self.assertEqual(new_feed.events, ())
        feed.close()
        new_feed.close()

    def test_activity_alert_is_visual_and_acknowledge_is_ui_only(self) -> None:
        feed = ActivityFeed(
            max_events=3,
            alarm_flash_seconds=8.0,
            alarm_flash_interval_ms=500,
        )
        feed.add_event(
            ActivityEventDTO(
                sequence_id=1,
                event_time="2026-01-01 12:00:00",
                domain="person",
                identity_id=1,
                display_id="P001",
                event_type="enrollment",
            )
        )
        self.assertEqual(feed.unacknowledged_count, 0)
        self.assertIsNone(feed._cards[0]._flash_timer)

        feed.add_event(
            ActivityEventDTO(
                sequence_id=2,
                event_time="2026-01-01 12:00:01",
                domain="person",
                identity_id=2,
                display_id="P002",
                event_type="recognition",
                requires_attention=True,
            )
        )
        card = feed._cards[0]
        self.assertEqual(feed.unacknowledged_count, 1)
        self.assertIn("未确认", feed._title.text())
        self.assertNotIn(
            "重点目标出现",
            [label.text() for label in card.findChildren(QLabel)],
        )
        self.assertTrue(card.flash_timer_active)
        self.assertIsNotNone(card._acknowledge_button)
        card._acknowledge_button.click()
        self.app.processEvents()
        self.assertTrue(card.acknowledged_state)
        self.assertFalse(card.flash_timer_active)
        self.assertEqual(feed.unacknowledged_count, 0)
        self.assertIn("已确认", card._status_label.text())
        self.assertEqual(len(feed.events), 2)
        feed.close()

    def test_runtime_activity_dto_carries_attention_without_persistence(self) -> None:
        worker = RuntimeWorker(load_config("config/config.yaml"))
        events = []
        worker.activity_event_ready.connect(events.append)
        worker._publish_activity_event(
            domain="person",
            identity_id=1,
            display_id="P001",
            event_type="recognition",
            requires_attention=True,
        )
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].requires_attention)
        worker._publish_activity_event(
            domain="person",
            identity_id=2,
            display_id="P002",
            event_type="enrollment",
            requires_attention=False,
        )
        self.assertFalse(events[1].requires_attention)

    def test_gallery_recovery_alert_is_independent_of_recognition_flag(self) -> None:
        worker = RuntimeWorker(load_config("config/config.yaml"))
        events = []
        worker.activity_event_ready.connect(events.append)
        identity = SimpleNamespace(person_id=1, recognition_enabled=False)
        gallery = SimpleNamespace(
            person_for_session_target=lambda _target_id: identity,
        )
        manager = SimpleNamespace(targets={7: object()})
        match = SimpleNamespace(
            target_id=7,
            similarity=0.95,
            candidate=SimpleNamespace(track=SimpleNamespace(track_id=11)),
        )

        worker._log_recovery_events("person", [match], gallery, manager)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, "recovery")
        self.assertEqual(events[0].display_id, "P001")
        self.assertTrue(events[0].requires_attention)


if __name__ == "__main__":
    unittest.main()
