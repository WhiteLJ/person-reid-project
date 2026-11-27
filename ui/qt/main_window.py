"""Formal Qt Widgets main window for MVP-10."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QPoint, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget

from src.config import AppConfig
from .appearance_log_page import AppearanceLogPage
from .activity_feed import ActivityFeed
from .gallery_page import GalleryPage
from .models import AppearanceLogRecordDTO, GalleryRecordDTO, RuntimeFrame, SelectionResultDTO
from .runtime_worker import RuntimeWorker
from .widgets.video_canvas import VideoCanvas


class TargetDecisionPopup(QFrame):
    saveRequested = pyqtSignal()
    discardRequested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        self.save_button = QPushButton("\u4fdd\u5b58\u76ee\u6807")
        self.discard_button = QPushButton("\u4e0d\u4fdd\u5b58")
        button_font = QFont(self.font())
        button_font.setPointSize(18)
        self.save_button.setFont(button_font)
        self.discard_button.setFont(button_font)
        self.save_button.setMinimumHeight(56)
        self.discard_button.setMinimumHeight(56)
        layout.addWidget(self.save_button)
        layout.addWidget(self.discard_button)
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.discard_button.clicked.connect(self.discardRequested.emit)


class QtMainWindow(QMainWindow):
    startEditRequested = pyqtSignal(str)
    submitRoiRequested = pyqtSignal(object)
    finishEditRequested = pyqtSignal()
    savePendingRequested = pyqtSignal()
    discardPendingRequested = pyqtSignal()
    deleteGalleryRequested = pyqtSignal(str, object, bool)
    importGalleryFileRequested = pyqtSignal(str, str)
    setGalleryRecognitionEnabledRequested = pyqtSignal(str, int, bool)
    refreshAppearanceLogRequested = pyqtSignal()
    exportAppearanceLogRequested = pyqtSignal(str)
    shutdownRequested = pyqtSignal()

    def __init__(self, config: AppConfig, source_override: str | None = None, parent=None, *, start_worker: bool = True) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Person + Vehicle Tracking System")
        self._shutdown_requested = False
        self._popup: TargetDecisionPopup | None = None
        self._last_frame: RuntimeFrame | None = None
        self._edit_mode: str | None = None
        self._edit_request_mode: str | None = None

        self.stack = QStackedWidget(self)
        self.main_page = QWidget()
        self.gallery_page = GalleryPage()
        self.appearance_log_page = AppearanceLogPage()
        self.stack.addWidget(self.main_page)
        self.stack.addWidget(self.gallery_page)
        self.stack.addWidget(self.appearance_log_page)
        self._build_main_page()
        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.thread = QThread(self)
        self.worker = RuntimeWorker(config, source_override)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.start)
        self.worker.runtime_ready.connect(self._runtime_ready)
        self.worker.frame_ready.connect(self._frame_ready)
        self.worker.selection_ready.connect(self._selection_ready)
        self.worker.selection_failed.connect(self._selection_failed)
        self.worker.edit_started.connect(self._edit_started)
        self.worker.edit_finished.connect(self._edit_finished)
        self.worker.gallery_rows_ready.connect(self._gallery_rows_ready)
        self.worker.appearance_log_rows_ready.connect(self._appearance_log_rows_ready)
        self.worker.appearance_log_changed.connect(self._appearance_log_changed)
        self.worker.activity_event_ready.connect(self.activity_feed.add_event)
        self.worker.gallery_mutation_done.connect(self._gallery_mutation_done)
        self.worker.status_message.connect(self._set_status)
        self.worker.fatal_error.connect(self._fatal_error)
        self.worker.shutdown_complete.connect(self._worker_shutdown_complete)
        self.startEditRequested.connect(self.worker.start_edit)
        self.submitRoiRequested.connect(self.worker.submit_roi)
        self.finishEditRequested.connect(self.worker.finish_edit)
        self.savePendingRequested.connect(self.worker.save_pending_selection)
        self.discardPendingRequested.connect(self.worker.discard_pending_selection)
        self.deleteGalleryRequested.connect(self.worker.delete_gallery)
        self.importGalleryFileRequested.connect(self.worker.import_gallery_file)
        self.gallery_page.recognitionEnabledChanged.connect(
            self.setGalleryRecognitionEnabledRequested.emit
        )
        self.setGalleryRecognitionEnabledRequested.connect(
            self.worker.set_gallery_recognition_enabled
        )
        self.refreshAppearanceLogRequested.connect(self.worker.refresh_appearance_log)
        self.exportAppearanceLogRequested.connect(self.worker.export_appearance_log)
        self.shutdownRequested.connect(self.worker.request_shutdown)
        self._update_edit_controls()
        if start_worker:
            self.thread.start()

    def _build_main_page(self) -> None:
        root = QVBoxLayout(self.main_page)
        root.setContentsMargins(8, 8, 8, 8)
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self.select_button = QPushButton("\u6846\u9009")
        self.remove_button = QPushButton("\u64a4\u9500")
        self.database_button = QPushButton("\u6570\u636e\u5e93")
        self.minimize_button = QPushButton("\u6700\u5c0f\u5316")
        self.quit_button = QPushButton("\u9000\u51fa")
        for button in (
            self.select_button,
            self.remove_button,
            self.database_button,
            self.minimize_button,
            self.quit_button,
        ):
            button_font = QFont(button.font())
            button_font.setPointSize(17)
            button.setFont(button_font)
            button.setMinimumHeight(56)
            button.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Fixed,
            )
            toolbar.addWidget(button, 1)
        self.select_button.setCheckable(True)
        self.remove_button.setCheckable(True)
        active_style = "QPushButton:checked { background-color: #2f75b5; color: white; }"
        self.select_button.setStyleSheet(active_style)
        self.remove_button.setStyleSheet(active_style)
        root.addLayout(toolbar)
        self.video_canvas = VideoCanvas()
        content_layout = QHBoxLayout()
        content_layout.setSpacing(8)
        content_layout.addWidget(self.video_canvas, 1)
        self.activity_feed = ActivityFeed(
            max_events=self.config.activity_feed.max_events,
            alarm_flash_seconds=self.config.activity_feed.alarm_flash_seconds,
            alarm_flash_interval_ms=self.config.activity_feed.alarm_flash_interval_ms,
        )
        content_layout.addWidget(self.activity_feed, 0)
        root.addLayout(content_layout, 1)
        self.status_label = QLabel("\u6b63\u5728\u542f\u52a8...")
        self.status_label.setMinimumHeight(28)
        root.addWidget(self.status_label)
        self.select_button.clicked.connect(lambda _checked=False: self._toggle_edit("select"))
        self.remove_button.clicked.connect(lambda _checked=False: self._toggle_edit("remove"))
        self.database_button.clicked.connect(self._open_gallery)
        self.minimize_button.clicked.connect(self.showMinimized)
        self.quit_button.clicked.connect(self._confirm_quit)
        self.video_canvas.roiSelected.connect(self.submitRoiRequested.emit)
        self.gallery_page.backRequested.connect(self._back_to_tracking)
        self.gallery_page.deleteRequested.connect(self._confirm_gallery_delete)
        self.gallery_page.importRequested.connect(self._choose_gallery_import)
        self.gallery_page.appearanceLogRequested.connect(self._open_appearance_log)
        self.appearance_log_page.backRequested.connect(self._back_to_tracking)
        self.appearance_log_page.exportRequested.connect(
            self._choose_appearance_log_export
        )
        self.appearance_log_page.refreshRequested.connect(
            self.refreshAppearanceLogRequested.emit
        )
        self._update_responsive_layout()

    def _update_responsive_layout(self) -> None:
        """Keep the activity feed bounded and the video area expanding."""

        if hasattr(self, "activity_feed"):
            self.activity_feed.set_responsive_width(self.width())
        if not hasattr(self, "select_button"):
            return
        point_size = 19 if self.width() >= 1400 else 17
        for button in (
            self.select_button,
            self.remove_button,
            self.database_button,
            self.minimize_button,
            self.quit_button,
        ):
            font = QFont(button.font())
            font.setPointSize(point_size)
            button.setFont(font)
            button.setMinimumHeight(58 if self.width() >= 1400 else 56)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._update_responsive_layout()
        super().resizeEvent(event)

    def _runtime_ready(self) -> None:
        self._set_status("\u8fd0\u884c\u4e2d")

    def _frame_ready(self, runtime_frame: RuntimeFrame) -> None:
        self._last_frame = runtime_frame
        self.video_canvas.set_frame(runtime_frame.annotated_bgr)
        if self._edit_mode is None and self._edit_request_mode is None:
            self._set_status(
                f"{runtime_frame.backend} | {runtime_frame.source_label} | FPS {runtime_frame.fps:.1f} | "
                f"P {runtime_frame.person_active_count}/{runtime_frame.person_lost_count} "
                f"G{runtime_frame.person_gallery_count} | "
                f"V {runtime_frame.vehicle_active_count}/{runtime_frame.vehicle_lost_count} "
                f"G{runtime_frame.vehicle_gallery_count}"
            )

    def _toggle_edit(self, mode: str) -> None:
        if mode not in {"select", "remove"}:
            return
        if self._edit_mode is None:
            if self._popup is not None:
                return
            if self._edit_request_mode is not None:
                return
            self._edit_request_mode = mode
            self._update_edit_controls()
            self.startEditRequested.emit(mode)
            return
        if self._edit_mode != mode:
            return
        self._request_finish_edit()

    def _begin_edit(self, mode: str) -> None:
        """Backward-compatible internal alias for the mouse toggle action."""

        self._toggle_edit(mode)

    def _request_finish_edit(self) -> None:
        if self._popup is not None:
            self._set_status("\u8bf7\u5148\u9009\u62e9 \u4fdd\u5b58\u76ee\u6807 \u6216 \u4e0d\u4fdd\u5b58")
            self._update_edit_controls()
            return
        if self._edit_mode is not None:
            self.finishEditRequested.emit()
            self._update_edit_controls()

    def _edit_started(self, mode: str) -> None:
        self._edit_request_mode = None
        self._edit_mode = mode
        text = (
            "\u6846\u9009\u6a21\u5f0f\uff1a\u62d6\u52a8\u9f20\u6807\u9009\u62e9\u76ee\u6807\uff0c\u518d\u6b21\u70b9\u51fb\u201c\u5b8c\u6210\u6846\u9009\u201d\u7ed3\u675f"
            if mode == "select"
            else "\u64a4\u9500\u6a21\u5f0f\uff1a\u62d6\u52a8\u9f20\u6807\u9009\u62e9\u76ee\u6807\uff0c\u518d\u6b21\u70b9\u51fb\u201c\u5b8c\u6210\u64a4\u9500\u201d\u7ed3\u675f"
        )
        self.video_canvas.begin_edit(text)
        self._update_edit_controls()

    def _edit_finished(self) -> None:
        self.video_canvas.end_edit()
        self._edit_mode = None
        self._edit_request_mode = None
        self._update_edit_controls()

    def _selection_ready(self, result: SelectionResultDTO) -> None:
        self._set_status(f"\u5df2\u9009\u62e9 {result.domain} T{result.track_id}\uff0c\u8bf7\u9009\u62e9\u662f\u5426\u4fdd\u5b58")
        self._close_popup()
        self.video_canvas.setEnabled(False)
        self._popup = TargetDecisionPopup(self)
        self._popup.saveRequested.connect(self._save_popup_target)
        self._popup.discardRequested.connect(self._discard_popup_target)
        transform = self.video_canvas.transform
        if transform is not None:
            rect = transform.source_roi_to_widget(result.bbox)
            self._popup.adjustSize()
            anchor = self.video_canvas.mapToGlobal(
                QPoint(int(round(rect.right())), int(round(rect.bottom())))
            )
            screen = QApplication.screenAt(anchor) or self.screen()
            available = screen.availableGeometry()
            x = min(max(available.left(), anchor.x()), available.right() - self._popup.width())
            y = min(max(available.top(), anchor.y()), available.bottom() - self._popup.height())
            self._popup.move(x, y)
        self._popup.show()

    def _save_popup_target(self) -> None:
        self._close_popup()
        self.savePendingRequested.emit()

    def _discard_popup_target(self) -> None:
        self._close_popup()
        self.discardPendingRequested.emit()

    def _close_popup(self) -> None:
        if self._popup is not None:
            self._popup.close()
            self._popup.deleteLater()
            self._popup = None
        self.video_canvas.setEnabled(True)

    def _selection_failed(self, message: str) -> None:
        if self._edit_request_mode is not None and self._edit_mode is None:
            self._edit_request_mode = None
            self._update_edit_controls()
        self._set_status(message)

    def _update_edit_controls(self) -> None:
        active = self._edit_mode
        pending = self._edit_request_mode is not None
        select_active = active == "select"
        remove_active = active == "remove"
        self.select_button.setChecked(select_active)
        self.remove_button.setChecked(remove_active)
        self.select_button.setText("\u5b8c\u6210\u6846\u9009" if select_active else "\u6846\u9009")
        self.remove_button.setText("\u5b8c\u6210\u64a4\u9500" if remove_active else "\u64a4\u9500")
        self.select_button.setEnabled(not pending and not remove_active)
        self.remove_button.setEnabled(not pending and not select_active)
        self.database_button.setEnabled(not pending and active is None)
        self.minimize_button.setEnabled(True)
        self.quit_button.setEnabled(True)

    def _open_gallery(self) -> None:
        self.stack.setCurrentWidget(self.gallery_page)

    def _open_appearance_log(self) -> None:
        self.stack.setCurrentWidget(self.appearance_log_page)
        self.refreshAppearanceLogRequested.emit()

    def _choose_appearance_log_export(self) -> None:
        default_directory = Path("/home/HwHiAiUser/person_reid/log")
        default_name = datetime.now().strftime(
            "log_%Y-%m-%d_%H-%M-%S.txt"
        )
        try:
            default_directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            # The worker will report a clear error if the selected directory
            # cannot be created or written.
            pass
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出出现记录",
            str(default_directory / default_name),
            "Text Files (*.txt)",
        )
        if path:
            self.exportAppearanceLogRequested.emit(path)

    def _back_to_tracking(self) -> None:
        self.stack.setCurrentWidget(self.main_page)

    def _choose_gallery_import(self, domain: str) -> None:
        if domain not in {"person", "vehicle"}:
            return
        default_directory = Path(__file__).resolve().parents[2] / "file"
        dialog = QFileDialog(self)
        dialog.setWindowTitle("\u8bfb\u53d6\u5916\u90e8\u6587\u4ef6")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilter("Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        if default_directory.is_dir():
            dialog.setDirectory(str(default_directory))
        self._prepare_file_dialog(dialog)
        if dialog.exec() == QFileDialog.DialogCode.Accepted:
            selected = dialog.selectedFiles()
            if selected:
                self.importGalleryFileRequested.emit(domain, selected[0])

    def _prepare_file_dialog(self, dialog: QFileDialog) -> None:
        """Make the external-image dialog usable on the 1024x768 Atlas screen."""

        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        available_width = available.width() if available is not None else 1024
        available_height = available.height() if available is not None else 768
        width = max(320, min(900, available_width - 80))
        height = max(360, min(650, available_height - 80))
        dialog.setMinimumSize(width, height)
        dialog.resize(width, height)
        font = QFont(dialog.font())
        font.setPointSize(16)
        dialog.setFont(font)
        dialog.setStyleSheet(
            "QPushButton { min-width: 120px; min-height: 44px; "
            "font-size: 16pt; }"
        )

    def _gallery_rows_ready(self, records: tuple[GalleryRecordDTO, ...]) -> None:
        self.gallery_page.set_records(records)

    def _appearance_log_rows_ready(
        self, records: tuple[AppearanceLogRecordDTO, ...]
    ) -> None:
        self.appearance_log_page.set_records(records)

    def _appearance_log_changed(self) -> None:
        if self.stack.currentWidget() is self.appearance_log_page:
            self.refreshAppearanceLogRequested.emit()

    def _confirm_gallery_delete(self, domain: str, ids, batch: bool) -> None:
        values = [int(ids)] if isinstance(ids, int) else [int(value) for value in ids]
        if not values:
            return
        title = "\u6279\u91cf\u5220\u9664" if batch else "\u5220\u9664\u76ee\u6807"
        text = f"\u786e\u8ba4\u5220\u9664 {len(values)} \u4e2a\u6301\u4e45\u8eab\u4efd\u5417?\nSessionTarget \u4e0d\u4f1a\u505c\u6b62\u8ddf\u8e2a."
        if QMessageBox.question(
            self,
            title,
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        self.deleteGalleryRequested.emit(domain, values, batch)

    def _gallery_mutation_done(self, message: str) -> None:
        self._set_status(message)

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _fatal_error(self, message: str) -> None:
        self._set_status(f"\u8fd0\u884c\u5931\u8d25: {message}")
        QMessageBox.critical(self, "\u8fd0\u884c\u5931\u8d25", message)
        self._request_shutdown()

    def _confirm_quit(self) -> None:
        if self._ask_exit_confirmation() == QMessageBox.StandardButton.Yes:
            self._request_shutdown()

    def _ask_exit_confirmation(self) -> QMessageBox.StandardButton:
        """Show the same large exit confirmation for button and window-close exits."""

        box = QMessageBox(self)
        box.setWindowTitle("\u9000\u51fa")
        box.setText("\u786e\u8ba4\u9000\u51fa\u7a0b\u5e8f\u5417?")
        # Do not reserve a left-side icon column: it shifts the message label
        # to the right even when the label itself is center-aligned.
        box.setIcon(QMessageBox.Icon.NoIcon)
        message_label = box.findChild(QLabel, "qt_msgbox_label")
        if message_label is not None:
            message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        available_width = available.width() if available is not None else 1024
        available_height = available.height() if available is not None else 768
        width = max(360, min(560, available_width - 80))
        height = max(180, min(280, available_height - 80))
        box.setMinimumSize(width, height)
        box.resize(width, height)
        font = QFont(box.font())
        font.setPointSize(18)
        box.setFont(font)
        box.setStyleSheet(
            "QLabel { min-width: 420px; font-size: 18pt; } "
            "QPushButton { min-width: 120px; min-height: 50px; "
            "font-size: 18pt; }"
        )
        return box.exec()

    def _request_shutdown(self) -> None:
        if self._shutdown_requested:
            return
        self._shutdown_requested = True
        self.shutdownRequested.emit()

    def _worker_shutdown_complete(self) -> None:
        self.thread.quit()
        self.thread.wait(5000)
        QApplication.instance().quit()

    def closeEvent(self, event) -> None:
        if self._shutdown_requested:
            event.accept()
            return
        if self._ask_exit_confirmation() == QMessageBox.StandardButton.Yes:
            self._request_shutdown()
            event.accept()
        else:
            event.ignore()


MainWindow = QtMainWindow


def launch_qt(config: AppConfig, source_override: str | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    window = QtMainWindow(config, source_override)
    window.showFullScreen()
    return app.exec()
