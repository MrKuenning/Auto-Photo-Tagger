import shutil
import subprocess
import sys
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".heic",
    ".heif",
}


class StripWorker(QObject):
    log_message = pyqtSignal(str)
    batch_progress = pyqtSignal(int, int)  # (batches_done, total_batches)
    finished = pyqtSignal()

    def __init__(
        self,
        exiftool_path: str,
        images: list[Path],
        overwrite: bool,
        batch_size: int = 150,
    ):
        super().__init__()
        self.exiftool_path = exiftool_path
        self.images = images
        self.overwrite = overwrite
        self.batch_size = batch_size
        self._cancel_requested = False

    def cancel(self):
        self._cancel_requested = True

    def run(self):
        batches = [
            self.images[i : i + self.batch_size]
            for i in range(0, len(self.images), self.batch_size)
        ]
        total_batches = len(batches)
        total_updated = 0
        total_unchanged = 0

        for idx, batch in enumerate(batches, start=1):
            if self._cancel_requested:
                self.log_message.emit(
                    f"Cancelled after {idx - 1}/{total_batches} batches."
                )
                break

            cmd = [
                self.exiftool_path,
                "-FileModifyDate<FileModifyDate",
                "-IPTC:Keywords=",
                "-XMP-dc:Subject=",
                "-EXIF:XPKeywords=",
            ]
            if self.overwrite:
                cmd.append("-overwrite_original")
            cmd.extend(str(p) for p in batch)

            try:
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0:
                    updated, unchanged = self._parse_counts(res.stdout)
                    total_updated += updated
                    total_unchanged += unchanged
                    summary = " | ".join(
                        line.strip() for line in res.stdout.splitlines() if line.strip()
                    )
                    self.log_message.emit(
                        f"Batch {idx}/{total_batches} ({len(batch)} files): {summary}"
                    )
                else:
                    err = res.stderr.strip() or "Unknown ExifTool error"
                    self.log_message.emit(
                        f"Batch {idx}/{total_batches} FAIL: {err}"
                    )
            except OSError as exc:
                self.log_message.emit(f"Batch {idx}/{total_batches} ERROR: {exc}")

            self.batch_progress.emit(idx, total_batches)

        self.log_message.emit(
            f"Done. Total updated: {total_updated} | Total unchanged: {total_unchanged}"
        )
        self.finished.emit()

    @staticmethod
    def _parse_counts(stdout: str) -> tuple[int, int]:
        updated = 0
        unchanged = 0
        for line in stdout.splitlines():
            clean = line.strip().lower()
            parts = clean.split()
            if len(parts) >= 4 and parts[1:4] == ["image", "files", "updated"] and parts[0].isdigit():
                updated += int(parts[0])
            elif len(parts) >= 4 and parts[1:4] == ["image", "files", "unchanged"] and parts[0].isdigit():
                unchanged += int(parts[0])
        return updated, unchanged


class KeywordStripperBox(QWidget):
    def __init__(self, on_files_dropped):
        super().__init__()
        self.on_files_dropped = on_files_dropped
        self._enabled = True
        self.setAcceptDrops(True)
        self.setMinimumHeight(130)
        self._set_idle_style()

        layout = QVBoxLayout(self)
        self.label = QLabel(
            "Drop images or folders here to strip keywords\n"
            "(keeps people / face region tags and restores modified date)"
        )
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.label)

    def set_drop_enabled(self, enabled: bool):
        self._enabled = enabled
        self.setAcceptDrops(enabled)
        if not enabled:
            self.label.setText("Processing batch... please wait or click Cancel")
        else:
            self.label.setText(
                "Drop images or folders here to strip keywords\n"
                "(keeps people / face region tags and restores modified date)"
            )
            self._set_idle_style()

    def _set_idle_style(self):
        self.setStyleSheet(
            """
            QWidget {
                border: 2px dashed #6b7280;
                border-radius: 10px;
                background-color: #f9fafb;
                color: #111827;
                font-size: 14px;
            }
            """
        )

    def _set_active_style(self):
        self.setStyleSheet(
            """
            QWidget {
                border: 2px dashed #2563eb;
                border-radius: 10px;
                background-color: #eff6ff;
                color: #1d4ed8;
                font-size: 14px;
                font-weight: 600;
            }
            """
        )

    def dragEnterEvent(self, event: QDragEnterEvent):
        if self._enabled and event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_active_style()
        else:
            event.ignore()

    def dragLeaveEvent(self, event):
        self._set_idle_style()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent):
        if not self._enabled:
            event.ignore()
            return
        self._set_idle_style()
        paths = [
            Path(url.toLocalFile())
            for url in event.mimeData().urls()
            if url.isLocalFile()
        ]
        if paths:
            event.acceptProposedAction()
            self.on_files_dropped(paths)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photo Keyword Stripper (Keep People Tags)")
        self.resize(620, 420)

        self._thread: QThread | None = None
        self._worker: StripWorker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        self.drop_box = KeywordStripperBox(self.handle_dropped_paths)
        main_layout.addWidget(self.drop_box)

        options_row = QHBoxLayout()
        self.overwrite_cb = QCheckBox("Overwrite original files (no *_original backup)")
        self.overwrite_cb.setChecked(True)
        options_row.addWidget(self.overwrite_cb)

        options_row.addStretch()

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_processing)
        options_row.addWidget(self.cancel_btn)

        main_layout.addLayout(options_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setPlaceholderText("Activity log will appear here...")
        main_layout.addWidget(self.log)

        self.exiftool_path = shutil.which("exiftool")
        if not self.exiftool_path:
            self.append_log(
                "ERROR: 'exiftool' was not found on PATH. Install ExifTool before dropping files."
            )
            self.drop_box.set_drop_enabled(False)

    def append_log(self, message: str):
        self.log.append(message)

    def collect_images(self, paths: list[Path]) -> list[Path]:
        images: list[Path] = []
        for p in paths:
            if p.is_dir():
                for child in p.rglob("*"):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                        images.append(child)
            elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                images.append(p)
        return images

    def handle_dropped_paths(self, paths: list[Path]):
        if not self.exiftool_path:
            self.append_log("Skipped: ExifTool is not installed.")
            return
        if self._thread is not None and self._thread.isRunning():
            self.append_log("Busy: A batch job is already running.")
            return

        images = self.collect_images(paths)
        if not images:
            self.append_log("No supported image files found in dropped items.")
            return

        self.append_log(f"Found {len(images)} image(s). Starting background batch job...")
        self.progress_bar.setRange(0, len(images))
        self.progress_bar.setValue(0)
        self.drop_box.set_drop_enabled(False)
        self.cancel_btn.setEnabled(True)

        batch_size = 150
        self._thread = QThread(self)
        self._worker = StripWorker(
            exiftool_path=self.exiftool_path,
            images=images,
            overwrite=self.overwrite_cb.isChecked(),
            batch_size=batch_size,
        )
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.log_message.connect(self.append_log)
        self._worker.batch_progress.connect(
            lambda done, total: self._on_batch_progress(done, total, len(images), batch_size)
        )
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._cleanup_thread)

        self._thread.start()

    def _on_batch_progress(
        self, done_batches: int, total_batches: int, total_images: int, batch_size: int
    ):
        processed_images = min(done_batches * batch_size, total_images)
        self.progress_bar.setValue(processed_images)
        if done_batches == total_batches:
            self.progress_bar.setValue(total_images)

    def cancel_processing(self):
        if self._worker is not None:
            self.cancel_btn.setEnabled(False)
            self._worker.cancel()

    def _on_worker_finished(self):
        self.cancel_btn.setEnabled(False)
        self.drop_box.set_drop_enabled(True)

    def _cleanup_thread(self):
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None

    def closeEvent(self, event):
        if self._thread is not None and self._thread.isRunning():
            if self._worker is not None:
                self._worker.cancel()
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()