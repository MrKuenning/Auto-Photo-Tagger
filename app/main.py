"""
Auto Photo Tagger - Modern Desktop UI (PyQt6)
High-performance virtualized image browser with GPU-accelerated WD SwinV2/ConvNeXt tagger,
batch inference, persistent ExifTool metadata writing, and 5-column tag library management.
"""

import sys
import os
import json
import shutil
from pathlib import Path

# Ensure stdout/stderr are valid streams in windowless mode (pythonw.exe / PyInstaller --windowed)
# Prevents "'NoneType' object has no attribute 'write'" in libraries like tqdm / huggingface_hub
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# Ensure app directory is on sys.path
_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from PIL import Image, ImageOps

from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QRunnable, QThreadPool, QSize,
    QPoint, QRect, QObject, QItemSelectionModel, QEvent, QStringListModel
)
from PyQt6.QtGui import (
    QPixmap, QImage, QImageReader, QIcon, QFont, QFontMetrics, QColor, QPainter, QBrush, QPen,
    QAction, QCursor, QTransform
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QListWidget, QListWidgetItem, QLabel, QPushButton,
    QSlider, QComboBox, QLineEdit, QTextEdit, QTextBrowser, QProgressBar, QFrame,
    QFileDialog, QMessageBox, QMenu, QTabWidget, QScrollArea,
    QGridLayout, QSizePolicy, QDialog, QStackedWidget, QAbstractItemView,
    QLayout, QCheckBox, QInputDialog, QCompleter, QStyledItemDelegate,
    QStyleOptionViewItem, QStyle
)

from tagger_engine import (
    TaggerEngine, AVAILABLE_MODELS, DEFAULT_MODEL, SUPPORTED_EXTENSIONS,
    is_model_installed, find_images_in_folder, format_tag, normalize_tag
)
from clip_engine import ClipAttributeEngine, load_custom_attributes, save_custom_attributes
from tag_library import TagLibrary
from metadata_handler import MetadataHandler
from exiftool_installer import (
    find_exiftool, verify_exiftool, download_and_install_exiftool, install_via_winget
)

# ── Version Info ──────────────────────────────────────────────────────────
APP_VERSION = "1.4.4"
APP_BUILD_STRING = f"v{APP_VERSION}"

# ── Color Palette & Stylesheet ───────────────────────────────────────────────

def _resolve_asset_path(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if hasattr(sys, "_MEIPASS"):
            meipass_assets = Path(sys._MEIPASS) / "assets" / filename
            if meipass_assets.exists():
                return meipass_assets
            meipass_p = Path(sys._MEIPASS) / filename
            if meipass_p.exists():
                return meipass_p
        for base in (exe_dir / "assets", exe_dir, exe_dir / "_internal" / "assets"):
            candidate = base / filename
            if candidate.exists():
                return candidate
    return Path(__file__).resolve().parent.parent / "assets" / filename


CHECK_ICON_PATH = _resolve_asset_path("check_icon.png").resolve().as_posix()
APP_ICON_PNG = _resolve_asset_path("app_icon.png").resolve()
APP_ICON_ICO = _resolve_asset_path("app_icon.ico").resolve()

DARK_STYLE = f"""
QMainWindow {{
    background-color: #0d1117;
}}

QWidget {{
    color: #e6edf3;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    font-size: 13px;
}}

QLabel {{
    background-color: transparent;
    color: #e6edf3;
}}

QFrame {{
    background-color: transparent;
    border: none;
}}

QFrame.card, #existingTagsCard {{
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
}}

QFrame.panel {{
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
}}

QPushButton {{
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 12px;
    font-weight: 600;
}}
QPushButton:hover {{
    background-color: #30363d;
    border-color: #8b949e;
}}
QPushButton:pressed {{
    background-color: #161b22;
}}
QPushButton:disabled {{
    background-color: #161b22;
    color: #484f58;
    border-color: #21262d;
}}

QPushButton.primary {{
    background-color: #238636;
    border-color: #2ea043;
    color: #ffffff;
}}
QPushButton.primary:hover {{
    background-color: #2ea043;
}}
QPushButton.primary:disabled {{
    background-color: #161b22;
    color: #484f58;
    border-color: #21262d;
}}

QPushButton.accent {{
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}}
QPushButton.accent:hover {{
    background-color: #388bfd;
}}

QPushButton.danger {{
    background-color: #da3633;
    border-color: #f85149;
    color: #ffffff;
}}
QPushButton.danger:hover {{
    background-color: #f85149;
}}

QComboBox {{
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 10px;
    font-weight: 500;
}}
QComboBox:hover {{
    border-color: #58a6ff;
}}
QComboBox QAbstractItemView {{
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    selection-color: #ffffff;
}}

QLineEdit {{
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 10px;
}}
QLineEdit:focus {{
    border-color: #58a6ff;
}}

QTextEdit {{
    background-color: #0d1117;
    color: #8b949e;
    border: 1px solid #30363d;
    border-radius: 6px;
    font-family: Consolas, monospace;
    font-size: 11px;
}}

QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
}}
QListWidget::item {{
    background-color: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    margin: 2px 4px;
    padding: 4px;
}}
QListWidget::item:hover {{
    background-color: #21262d;
    border-color: #30363d;
}}
QListWidget::item:selected {{
    background-color: rgba(31, 111, 235, 0.13);
    border-color: #58a6ff;
}}

QProgressBar {{
    background-color: #161b22;
    border: none;
    border-radius: 3px;
    height: 6px;
    text-align: center;
}}
QProgressBar::chunk {{
    background-color: #58a6ff;
    border-radius: 3px;
}}

QScrollBar:vertical {{
    background: #0d1117;
    width: 10px;
    margin: 0;
}}
QScrollBar::handle:vertical {{
    background: #30363d;
    min-height: 20px;
    border-radius: 5px;
}}
QScrollBar::handle:vertical:hover {{
    background: #58a6ff;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QTabWidget::pane {{
    border: 1px solid #30363d;
    background-color: #161b22;
    border-radius: 8px;
}}
QTabBar::tab {{
    background-color: #21262d;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    padding: 8px 18px;
    margin-right: 4px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    font-weight: 600;
}}
QTabBar::tab:selected {{
    background-color: #161b22;
    color: #58a6ff;
    border-color: #30363d;
}}
QTabBar::tab:hover:!selected {{
    background-color: #30363d;
    color: #e6edf3;
}}

QSplitter::handle {{
    background-color: #21262d;
    border-radius: 2px;
}}
QSplitter::handle:hover {{
    background-color: #58a6ff;
}}
QSplitter::handle:horizontal {{
    width: 6px;
}}
QSplitter::handle:vertical {{
    height: 6px;
}}

QCheckBox {{
    color: #e6edf3;
    spacing: 6px;
    background-color: transparent;
    font-size: 12px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #30363d;
    background-color: #21262d;
}}
QCheckBox::indicator:hover {{
    border-color: #58a6ff;
}}
QCheckBox::indicator:checked {{
    background-color: #1f6feb;
    border-color: #388bfd;
    image: url({CHECK_ICON_PATH});
}}
"""

def _resolve_config_file() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        config_dir = exe_dir / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        target = config_dir / "config.json"
        if not target.exists():
            seed_candidates = [exe_dir / "config.json"]
            if hasattr(sys, "_MEIPASS"):
                seed_candidates.append(Path(sys._MEIPASS) / "config" / "config.json")
            seed_candidates.append(exe_dir / "_internal" / "config" / "config.json")
            for src in seed_candidates:
                if src.exists():
                    try:
                        shutil.copy2(src, target)
                    except OSError:
                        pass
                    break
        return target
    return Path(__file__).resolve().parent.parent / "config" / "config.json"


CONFIG_FILE = _resolve_config_file()


# ── Background Worker Threads ────────────────────────────────────────────────

class BatchAnalyzeWorker(QThread):
    """Background worker for batch AI inference."""
    progress = pyqtSignal(int, int, str, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, engine: TaggerEngine, image_paths: list, batch_size: int = 16, clip_engine: ClipAttributeEngine = None, custom_attrs: dict = None, tag_library: TagLibrary = None, include_advanced: bool = True, rotations: dict = None):
        super().__init__()
        self.engine = engine
        self.image_paths = image_paths
        self.batch_size = batch_size
        self.clip_engine = clip_engine
        self.custom_attrs = custom_attrs or {}
        self.tag_library = tag_library
        self.include_advanced = include_advanced
        self.rotations = dict(rotations or {})

    def run(self):
        try:
            def cb(current, total, path, status):
                self.progress.emit(current, total, path, status)

            results = self.engine.tag_images_batch(
                self.image_paths,
                batch_size=self.batch_size,
                progress_callback=cb,
                rotations=self.rotations,
            )

            # Optional CLIP custom attribute pass (supports optional 'when_tags' triggers)
            if self.clip_engine and self.custom_attrs.get("enabled", False):
                groups = [
                    g for g in self.custom_attrs.get("groups", [])
                    if g.get("enabled", True) and g.get("options") and (self.include_advanced or not g.get("advanced", False))
                ]
                if groups:
                    threshold = float(self.custom_attrs.get("threshold", 0.65))
                    total = len(self.image_paths)
                    for idx, p in enumerate(self.image_paths, start=1):
                        res = results.get(p)
                        if not res or "error" in res:
                            continue
                        raw_tags = res.get("all_tags", [])
                        detected_set = {normalize_tag(t) for t in raw_tags}
                        if self.tag_library and raw_tags:
                            proc = self.tag_library.process_tags(raw_tags, include_advanced=self.include_advanced)
                            detected_set.update(normalize_tag(t) for t in proc.get("final_tags", []))

                        clip_details = self.clip_engine.predict_attributes_detailed(
                            p, groups, threshold=threshold, detected_tags=detected_set, include_advanced=self.include_advanced, rotation=self.rotations.get(p, 0)
                        )
                        if clip_details:
                            self.progress.emit(idx, total, p, f"Checking custom attributes ({idx}/{total})...")
                            res["clip_details"] = clip_details
                            to_remove = set()
                            for d in clip_details:
                                if d["winner"] is not None and d.get("replace_tags"):
                                    to_remove.update(normalize_tag(rt) for rt in d["replace_tags"])
                            if to_remove:
                                res["all_tags"] = [
                                    t for t in res.get("all_tags", [])
                                    if normalize_tag(t) not in to_remove
                                    and (not self.tag_library or normalize_tag(self.tag_library.get_status(t)[1]) not in to_remove)
                                ]
                                gen_existing = res.get("general", {})
                                for k in list(gen_existing.keys()):
                                    if normalize_tag(k) in to_remove:
                                        gen_existing.pop(k, None)
                            attr_hits = [d["winner"] for d in clip_details if d["winner"] is not None]
                            if attr_hits:
                                res["clip_tags"] = {tag: score for tag, score in attr_hits}
                                gen = res.setdefault("general", {})
                                all_tags = res.setdefault("all_tags", [])
                                for tag, score in attr_hits:
                                    gen[tag] = max(gen.get(tag, 0.0), score)
                                    if tag not in all_tags:
                                        all_tags.append(tag)

            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class BatchWriteWorker(QThread):
    """Background worker for ExifTool batch metadata writing."""
    progress = pyqtSignal(int, int, str, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, metadata_handler: MetadataHandler, tag_map: dict):
        super().__init__()
        self.handler = metadata_handler
        self.tag_map = tag_map

    def run(self):
        try:
            def cb(current, total, path, status):
                self.progress.emit(current, total, path, status)

            results = self.handler.write_tags_batch(
                self.tag_map,
                progress_callback=cb
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


class MetaReadWorker(QThread):
    """Background worker to read existing metadata tags from loaded images without blocking UI."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, metadata_handler: MetadataHandler, image_paths: list):
        super().__init__()
        self.handler = metadata_handler
        self.image_paths = list(image_paths)

    def run(self):
        try:
            if not self.handler or not self.image_paths:
                self.finished.emit({})
                return
            tags = self.handler.read_tags_batch(self.image_paths)
            self.finished.emit(tags)
        except Exception as e:
            self.finished.emit({})


class WingetInstallWorker(QThread):
    """Background worker to install ExifTool via winget without freezing UI."""
    progress = pyqtSignal(str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, target_location: str = None):
        super().__init__()
        self.target_location = target_location

    def run(self):
        try:
            def cb(msg):
                self.progress.emit(msg)

            path = install_via_winget(target_location=self.target_location, progress_callback=cb)
            self.finished.emit(path)
        except Exception as e:
            self.error.emit(str(e))


class ExifToolDownloadWorker(QThread):
    """Background worker to download and install ExifTool without freezing UI."""
    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def run(self):
        try:
            def cb(cur, tot, msg):
                self.progress.emit(cur, tot, msg)

            path = download_and_install_exiftool(progress_callback=cb)
            self.finished.emit(path)
        except Exception as e:
            self.error.emit(str(e))


class ExifToolSetupDialog(QDialog):
    """Clean dialog allowing the user to install ExifTool via winget, browse for existing, or download."""

    def __init__(self, parent=None, current_path: str = None):
        super().__init__(parent)
        self.setWindowTitle("ExifTool Setup")
        self.setFixedSize(540, 430)
        self.configured_path = None
        self.worker = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)

        header = QLabel("<b>📷 ExifTool Setup</b>")
        header.setStyleSheet("color: #58a6ff; font-size: 16px;")
        layout.addWidget(header)

        desc = QLabel(
            "ExifTool is required to write IPTC, XMP, and EXIF keywords directly into your images.<br>"
            "Choose one of the convenient installation options below:"
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 12px; line-height: 1.4;")
        layout.addWidget(desc)

        # Status row
        curr_text = current_path if current_path else "Not detected"
        self.status_lbl = QLabel(f"<b>Current Path:</b> <span style='color: #f0883e;'>{curr_text}</span>")
        self.status_lbl.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 6px 10px; font-size: 11px;")
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        # SECTION 1: Winget Install (Card)
        winget_card = QFrame()
        winget_card.setStyleSheet("background-color: #161b22; border: 1px solid #238636; border-radius: 8px; padding: 10px;")
        w_layout = QVBoxLayout(winget_card)
        w_layout.setContentsMargins(10, 8, 10, 8)
        w_layout.setSpacing(8)

        w_title = QLabel("<b>⚡ Option 1: Install with winget (Recommended)</b>")
        w_title.setStyleSheet("color: #3fb950; font-size: 13px;")
        w_layout.addWidget(w_title)

        w_desc = QLabel("Installs official Oliver Betz ExifTool package and automatically registers it on your PC.")
        w_desc.setStyleSheet("color: #8b949e; font-size: 11px;")
        w_layout.addWidget(w_desc)

        w_btn_row = QHBoxLayout()
        self.winget_btn = QPushButton("⚡ Install ExifTool via winget")
        self.winget_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                border: 1px solid #2ea043;
                border-radius: 6px;
                padding: 7px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #2ea043; }
        """)
        self.winget_btn.clicked.connect(self._on_winget_install)
        w_btn_row.addWidget(self.winget_btn)

        self.copy_cmd_btn = QPushButton("📋 Copy Command")
        self.copy_cmd_btn.setToolTip("Copy command: winget install --id OliverBetz.ExifTool -e")
        self.copy_cmd_btn.clicked.connect(self._copy_winget_cmd)
        w_btn_row.addWidget(self.copy_cmd_btn)
        w_btn_row.addStretch()

        w_layout.addLayout(w_btn_row)
        layout.addWidget(winget_card)

        # SECTION 2: Existing or Portable Download
        other_card = QFrame()
        other_card.setStyleSheet("background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 10px;")
        o_layout = QVBoxLayout(other_card)
        o_layout.setContentsMargins(10, 8, 10, 8)
        o_layout.setSpacing(8)

        o_title = QLabel("<b>Option 2: Locate Existing or Download Portable ZIP</b>")
        o_title.setStyleSheet("color: #e6edf3; font-size: 12px;")
        o_layout.addWidget(o_title)

        o_btn_row = QHBoxLayout()
        self.browse_btn = QPushButton("📁 Locate Existing exiftool.exe...")
        self.browse_btn.setToolTip("Select an existing exiftool.exe located in another folder on your PC")
        self.browse_btn.clicked.connect(self._on_browse)
        o_btn_row.addWidget(self.browse_btn)

        self.download_btn = QPushButton("⬇ Download Portable ZIP")
        self.download_btn.setToolTip("Download standalone package directly to the app directory")
        self.download_btn.clicked.connect(self._on_download)
        o_btn_row.addWidget(self.download_btn)
        o_btn_row.addStretch()

        o_layout.addLayout(o_btn_row)
        layout.addWidget(other_card)

        # Progress bar (hidden by default)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 4px;
                height: 10px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #238636;
                border-radius: 3px;
            }
        """)
        layout.addWidget(self.progress_bar)

        self.msg_lbl = QLabel("")
        self.msg_lbl.setStyleSheet("color: #3fb950; font-size: 11px;")
        layout.addWidget(self.msg_lbl)

        # Bottom Buttons
        bottom_layout = QHBoxLayout()
        bottom_layout.addStretch()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        bottom_layout.addWidget(self.cancel_btn)
        layout.addLayout(bottom_layout)

    def _copy_winget_cmd(self):
        cmd = "winget install --id OliverBetz.ExifTool -e"
        QApplication.clipboard().setText(cmd)
        self.msg_lbl.setStyleSheet("color: #3fb950; font-size: 11px;")
        self.msg_lbl.setText("Copied to clipboard: winget install --id OliverBetz.ExifTool -e")

    def _set_ui_busy(self, busy: bool):
        self.winget_btn.setEnabled(not busy)
        self.copy_cmd_btn.setEnabled(not busy)
        self.browse_btn.setEnabled(not busy)
        self.download_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(not busy)
        self.progress_bar.setVisible(busy)

    def _on_winget_install(self):
        self._set_ui_busy(True)
        self.progress_bar.setRange(0, 0)
        self.msg_lbl.setStyleSheet("color: #58a6ff; font-size: 11px;")
        self.msg_lbl.setText("Running winget install --id OliverBetz.ExifTool -e...")

        self.worker = WingetInstallWorker()
        self.worker.progress.connect(lambda msg: self.msg_lbl.setText(msg))
        self.worker.finished.connect(self._on_install_success)
        self.worker.error.connect(self._on_install_error)
        self.worker.start()

    def _on_browse(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Locate exiftool.exe",
            "C:\\",
            "ExifTool Executable (exiftool*.exe);;All Executables (*.exe)"
        )
        if file_path:
            valid, ver_or_err = verify_exiftool(file_path)
            if valid:
                self.configured_path = file_path
                self.msg_lbl.setStyleSheet("color: #3fb950; font-size: 11px;")
                self.msg_lbl.setText(f"ExifTool {ver_or_err} verified!")
                self.accept()
            else:
                QMessageBox.warning(
                    self,
                    "Invalid ExifTool Executable",
                    f"The selected file failed verification test:\n\n{ver_or_err}\n\nPlease select a valid exiftool.exe."
                )

    def _on_download(self):
        self._set_ui_busy(True)
        self.progress_bar.setRange(0, 0)
        self.msg_lbl.setStyleSheet("color: #58a6ff; font-size: 11px;")
        self.msg_lbl.setText("Starting download from official mirrors...")

        self.worker = ExifToolDownloadWorker()
        self.worker.progress.connect(self._on_download_progress)
        self.worker.finished.connect(self._on_install_success)
        self.worker.error.connect(self._on_install_error)
        self.worker.start()

    def _on_download_progress(self, cur, tot, msg):
        self.msg_lbl.setText(msg)
        if tot > 0:
            self.progress_bar.setRange(0, tot)
            self.progress_bar.setValue(cur)
        else:
            self.progress_bar.setRange(0, 0)

    def _on_install_success(self, path):
        self.configured_path = path
        self.msg_lbl.setStyleSheet("color: #3fb950; font-size: 11px;")
        self.msg_lbl.setText("ExifTool successfully configured!")
        self.accept()

    def _on_install_error(self, err):
        self._set_ui_busy(False)
        self.msg_lbl.setStyleSheet("color: #f85149; font-size: 11px;")
        self.msg_lbl.setText("Installation attempt failed.")
        QMessageBox.critical(
            self,
            "ExifTool Installation Error",
            f"{err}\n\n"
            "Tip: You can run this command in your PowerShell / Terminal:\n"
            "winget install --id OliverBetz.ExifTool -e\n\n"
            "Or click 'Locate Existing exiftool.exe' if you already have it installed."
        )


def extract_images_from_paths(paths: list) -> list:
    """Extract and de-duplicate supported images from dropped files and directories."""
    collected = []
    seen = set()
    ignored_dirs = {"venv", ".venv", "env", ".git", "__pycache__", "node_modules", ".gemini", ".idea", ".vscode"}

    for p in paths:
        path = Path(p)
        if not path.exists():
            continue
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                s = str(path.resolve())
                if s not in seen:
                    seen.add(s)
                    collected.append(s)
        elif path.is_dir():
            for root, dirs, files in os.walk(path):
                dirs[:] = [d for d in dirs if d.lower() not in ignored_dirs and not d.startswith(".")]
                for f in sorted(files):
                    f_path = Path(root) / f
                    if f_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                        s = str(f_path.resolve())
                        if s not in seen:
                            seen.add(s)
                            collected.append(s)
    return collected


class DropListWidget(QListWidget):
    """QListWidget supporting drag-and-drop of files and folders."""
    files_dropped = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.doItemsLayout()


class ImageListDelegate(QStyledItemDelegate):
    """Custom delegate rendering filename and individually color-coded badge pills (1-line if it fits, else 2-line)."""

    def _layout_metrics(self, option, meta, avail_w: int):
        fname = meta.get("fname", "")
        badges = meta.get("badges", [])

        fname_font = QFont(option.font)
        fname_font.setBold(False)
        fm_fname = QFontMetrics(fname_font)

        badge_font = QFont(option.font)
        badge_font.setPointSize(max(option.font.pointSize() - 1, 8))
        badge_font.setBold(True)
        fm_badge = QFontMetrics(badge_font)

        badges_total_w = sum(fm_badge.horizontalAdvance(t) + 12 + 5 for t, _ in badges)
        fname_w = fm_fname.horizontalAdvance(fname)
        one_line = (not badges) or (fname_w + 14 + badges_total_w <= avail_w)
        return one_line, fname_font, fm_fname, badge_font, fm_badge

    def sizeHint(self, option, index):
        sz = super().sizeHint(option, index)
        meta = index.data(Qt.ItemDataRole.UserRole + 1)
        if not meta:
            return sz
        icon_w = option.decorationSize.width() if option.decorationSize.isValid() and option.decorationSize.width() > 0 else 0
        icon_h = option.decorationSize.height() if option.decorationSize.isValid() and option.decorationSize.height() > 0 else 0
        vp_w = option.widget.viewport().width() if option.widget else 340
        avail_w = max(100, vp_w - (icon_w + 42 if icon_w > 0 else 36))
        one_line, _, fm_fname, _, fm_badge = self._layout_metrics(option, meta, avail_w)

        if one_line:
            h = max(icon_h + 8, fm_fname.height() + 10, 28)
        else:
            badge_h = fm_badge.height() + 4
            h = max(icon_h + 10, fm_fname.height() + 5 + badge_h + 12, 46)
        return QSize(sz.width(), h)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index):
        meta = index.data(Qt.ItemDataRole.UserRole + 1)
        if not meta:
            super().paint(painter, option, index)
            return

        # Draw selection, background, checkbox, and thumbnail icon without default text
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, opt.widget)

        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, opt.widget)
        if not text_rect.isValid():
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setClipRect(text_rect)

        fname = meta.get("fname", "")
        fname_color = QColor(meta.get("fname_color", "#e6edf3"))
        badges = meta.get("badges", [])  # list of (text, hex_color)
        one_line, fname_font, fm_fname, badge_font, fm_badge = self._layout_metrics(option, meta, max(20, text_rect.width() - 4))

        if one_line:
            # Single-line layout: filename on left + color-coded badge pills next to it
            badges_total_w = sum(fm_badge.horizontalAdvance(t) + 12 + 5 for t, _ in badges)
            avail_name_w = max(60, text_rect.width() - badges_total_w - 8)
            painter.setFont(fname_font)
            painter.setPen(fname_color)
            elided_name = fm_fname.elidedText(fname, Qt.TextElideMode.ElideMiddle, avail_name_w)
            name_w = min(avail_name_w, fm_fname.horizontalAdvance(elided_name))
            painter.drawText(QRect(text_rect.left() + 2, text_rect.top(), name_w, text_rect.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided_name)

            if badges:
                badge_h = fm_badge.height() + 4
                by = text_rect.top() + max(0, (text_rect.height() - badge_h) // 2)
                bx = text_rect.left() + name_w + 10
                self._draw_badges(painter, badges, bx, by, badge_h, badge_font, fm_badge, text_rect.right() - 2)
        else:
            # Two-line layout when list section is too narrow for 1 line
            line_h = fm_fname.height()
            badge_h = fm_badge.height() + 4
            total_h = line_h + 5 + badge_h if badges else line_h
            top_y = text_rect.top() + max(0, (text_rect.height() - total_h) // 2)

            painter.setFont(fname_font)
            painter.setPen(fname_color)
            elided_name = fm_fname.elidedText(fname, Qt.TextElideMode.ElideMiddle, max(20, text_rect.width() - 4))
            painter.drawText(QRect(text_rect.left() + 2, top_y, text_rect.width() - 4, line_h), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided_name)

            if badges:
                bx = text_rect.left() + 2
                by = top_y + line_h + 5
                self._draw_badges(painter, badges, bx, by, badge_h, badge_font, fm_badge, text_rect.right() - 2)

        painter.restore()

    def _draw_badges(self, painter: QPainter, badges: list, start_x: int, y: int, h: int, font: QFont, fm: QFontMetrics, max_x: int):
        painter.setFont(font)
        x = start_x
        for b_text, hex_color in badges:
            w = fm.horizontalAdvance(b_text) + 12
            if x + w > max_x:
                break
            c = QColor(hex_color)
            bg = QColor(c.red(), c.green(), c.blue(), 36)
            border = QColor(c.red(), c.green(), c.blue(), 170)
            rect = QRect(x, y, w, h)
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1))
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(c)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, b_text)
            x += w + 5


class ImagePreviewWidget(QFrame):
    """
    High-res preview widget with smooth dynamic scaling during resize and divider drags.
    Also accepts dropped images or folders directly.
    """
    files_dropped = pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.setMinimumSize(140, 140)
        self.setAcceptDrops(True)
        self.current_pixmap = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.label = QLabel("Select an image to preview\nor drag and drop images / folders anywhere")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("color: #6e7681; font-size: 13px; line-height: 1.4;")
        layout.addWidget(self.label)

    def set_image(self, path: str, rotation: int = 0):
        if not path or not Path(path).exists():
            self.current_pixmap = None
            self.label.setPixmap(QPixmap())
            self.label.setText("Select an image to preview\nor drag and drop images / folders anywhere")
            return
        try:
            reader = QImageReader(path)
            reader.setAutoTransform(True)
            qimg = reader.read()
            if not qimg.isNull():
                self.current_pixmap = QPixmap.fromImage(qimg)
            else:
                with Image.open(path) as raw_img:
                    img = ImageOps.exif_transpose(raw_img)
                    if img is None:
                        img = raw_img
                    if img.mode != "RGBA":
                        img = img.convert("RGBA")
                    data = img.tobytes("raw", "RGBA")
                    qimg2 = QImage(data, img.width, img.height, QImage.Format.Format_RGBA8888)
                    self.current_pixmap = QPixmap.fromImage(qimg2)

            if rotation % 360 != 0 and self.current_pixmap and not self.current_pixmap.isNull():
                self.current_pixmap = self.current_pixmap.transformed(
                    QTransform().rotate(rotation % 360),
                    Qt.TransformationMode.SmoothTransformation,
                )

            self._update_scaled_pixmap()
        except Exception:
            self.current_pixmap = None
            self.label.setPixmap(QPixmap())
            self.label.setText("Error loading preview")

    def _update_scaled_pixmap(self):
        if self.current_pixmap and not self.current_pixmap.isNull():
            target_size = self.size() - QSize(16, 16)
            if target_size.width() > 10 and target_size.height() > 10:
                scaled = self.current_pixmap.scaled(
                    target_size,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.label.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()


class ThumbnailRunnable(QRunnable):
    """Worker to load and generate image thumbnails asynchronously."""

    class Signals(QObject):
        loaded = pyqtSignal(str, QPixmap)

    def __init__(self, path: str, size: int = 128):
        super().__init__()
        self.path = path
        self.size = max(size, 128)
        self.signals = ThumbnailRunnable.Signals()

    def run(self):
        try:
            with Image.open(self.path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if img is None:
                    img = raw_img
                img.thumbnail((self.size, self.size), Image.Resampling.BILINEAR)
                # Convert PIL to QImage
                if img.mode != "RGBA":
                    img = img.convert("RGBA")
                data = img.tobytes("raw", "RGBA")
                qimg = QImage(data, img.width, img.height, QImage.Format.Format_RGBA8888)
                pixmap = QPixmap.fromImage(qimg)
                self.signals.loaded.emit(self.path, pixmap)
        except Exception:
            pass


# ── Searchable Alias Target Picker Dialog ────────────────────────────────────

class AliasPickerPopup(QDialog):
    """
    Searchable dialog to select an approved parent tag to alias to,
    or to select an existing tag to link as an alias.
    """
    def __init__(self, parent, source_tag: str, tag_library: TagLibrary, title: str = None, prompt: str = None, exclude_tags: list = None, allow_create_new: bool = True):
        super().__init__(parent)
        self.setWindowTitle(title or f"Alias Tag: {format_tag(source_tag)}")
        self.setFixedSize(460, 590 if allow_create_new else 520)
        self.source_tag = source_tag
        self.tag_library = tag_library
        self.exclude_tags = set(self.tag_library.normalize(t) for t in (exclude_tags or [source_tag]))
        self.allow_create_new = allow_create_new
        self.result_parent_tag = None
        self.keep_original = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        # Header info
        header_text = prompt or f"Choose an existing approved tag that <b>{format_tag(source_tag)}</b> should map to:"
        header_lbl = QLabel(header_text)
        header_lbl.setWordWrap(True)
        header_lbl.setStyleSheet("color: #e6edf3; font-size: 13px;")
        layout.addWidget(header_lbl)

        # Search bar
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Filter approved tags...")
        self.search_input.textChanged.connect(self._filter_list)
        layout.addWidget(self.search_input)

        # List of tags
        self.tag_list = QListWidget()
        self.tag_list.setStyleSheet("""
            QListWidget {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px;
            }
            QListWidget::item {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
                padding: 6px 10px;
                margin: 2px 0px;
                color: #e6edf3;
            }
            QListWidget::item:hover {
                background-color: #21262d;
                border-color: #58a6ff;
            }
            QListWidget::item:selected {
                background-color: rgba(31, 111, 235, 0.2);
                border-color: #58a6ff;
                color: #58a6ff;
            }
        """)
        self.tag_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tag_list.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.tag_list)

        # Populate tags list: tuples of (tag, category), hiding advanced tags when Advanced mode is OFF
        win = parent.window() if hasattr(parent, "window") else parent
        adv_enabled = getattr(parent, "advanced_tags_enabled", getattr(win, "advanced_tags_enabled", True))
        self.all_tags = []
        for cat in sorted(self.tag_library.approved.keys()):
            for tag in sorted(self.tag_library.approved[cat].keys()):
                if self.tag_library.normalize(tag) not in self.exclude_tags:
                    if adv_enabled or not self.tag_library.is_advanced(tag):
                        self.all_tags.append((tag, cat))

        self._filter_list(self.search_input.text())

        if self.allow_create_new:
            create_frame = QFrame()
            create_frame.setStyleSheet("""
                QFrame {
                    background-color: #161b22;
                    border: 1px solid #30363d;
                    border-radius: 6px;
                }
            """)
            create_layout = QVBoxLayout(create_frame)
            create_layout.setContentsMargins(10, 8, 10, 8)
            create_layout.setSpacing(6)

            create_lbl = QLabel(f"Or make a new tag to map <b>{format_tag(source_tag)}</b> to:")
            create_lbl.setStyleSheet("color: #8b949e; font-size: 11px; border: none; background: transparent;")
            create_layout.addWidget(create_lbl)

            create_row = QHBoxLayout()
            create_row.setSpacing(6)

            self.new_tag_input = QLineEdit()
            self.new_tag_input.setPlaceholderText("New tag name...")
            self.new_tag_input.textChanged.connect(self._on_new_tag_text_changed)
            self.new_tag_input.returnPressed.connect(self._create_and_alias)
            create_row.addWidget(self.new_tag_input, stretch=2)

            self.new_tag_cat_combo = QComboBox()
            self.new_tag_cat_combo.addItems(sorted(self.tag_library.approved.keys()) or ["General"])
            self.new_tag_cat_combo.setMinimumWidth(115)
            create_row.addWidget(self.new_tag_cat_combo, stretch=1)

            self.create_alias_btn = QPushButton("➕ Create & Alias")
            self.create_alias_btn.setEnabled(False)
            self.create_alias_btn.setStyleSheet("""
                QPushButton {
                    background-color: #1f6feb;
                    color: #ffffff;
                    font-weight: 600;
                    padding: 5px 10px;
                    border-radius: 5px;
                    border: none;
                    font-size: 11px;
                }
                QPushButton:hover { background-color: #388bfd; }
                QPushButton:disabled { background-color: #21262d; color: #484f58; }
            """)
            self.create_alias_btn.clicked.connect(self._create_and_alias)
            create_row.addWidget(self.create_alias_btn)

            create_layout.addLayout(create_row)
            layout.addWidget(create_frame)

            self.keep_original_chk = QCheckBox(f"Keep original tag ('{format_tag(source_tag)}') as well")
            self.keep_original_chk.setToolTip(
                "Unchecked: Standard alias replacement (only the parent tag is kept/written)\n"
                "Checked: Keeps the original tag AND adds a rule to also add the parent tag"
            )
            self.keep_original_chk.setStyleSheet("color: #e6edf3; font-size: 11px;")
            layout.addWidget(self.keep_original_chk)

        # Buttons at bottom
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        self.select_btn = QPushButton("✓ Set as Alias")
        self.select_btn.setEnabled(False)
        self.select_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 16px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
            QPushButton:disabled { background-color: #21262d; color: #484f58; }
        """)
        self.select_btn.clicked.connect(self._confirm_selection)
        btn_layout.addWidget(self.select_btn)

        layout.addLayout(btn_layout)

    def _filter_list(self, query: str):
        self.tag_list.clear()
        q = query.strip().lower().replace("_", " ")
        for tag, cat in self.all_tags:
            if not q or q in tag.lower().replace("_", " ") or q in cat.lower().replace("_", " "):
                item = QListWidgetItem(f"{format_tag(tag)}  ({cat})")
                item.setData(Qt.ItemDataRole.UserRole, tag)
                self.tag_list.addItem(item)

    def _on_selection_changed(self):
        items = self.tag_list.selectedItems()
        self.select_btn.setEnabled(len(items) > 0)

    def _on_item_double_clicked(self, item: QListWidgetItem):
        self._confirm_selection()

    def _confirm_selection(self):
        item = self.tag_list.currentItem()
        if item:
            self.result_parent_tag = item.data(Qt.ItemDataRole.UserRole)
            self.keep_original = hasattr(self, "keep_original_chk") and self.keep_original_chk.isChecked()
            self.accept()

    def _on_new_tag_text_changed(self, text: str):
        if hasattr(self, "create_alias_btn"):
            self.create_alias_btn.setEnabled(bool(text.strip()))

    def _create_and_alias(self):
        if not hasattr(self, "new_tag_input"):
            return
        raw_name = self.new_tag_input.text().strip()
        if not raw_name:
            return
        norm_new = self.tag_library.normalize(raw_name)
        if norm_new in self.exclude_tags:
            QMessageBox.warning(self, "Invalid Tag", "Cannot alias a tag to itself.")
            return
        cat = self.new_tag_cat_combo.currentText() or "General"
        self.tag_library.approve_tag(norm_new, cat)
        self.result_parent_tag = norm_new
        self.keep_original = hasattr(self, "keep_original_chk") and self.keep_original_chk.isChecked()
        self.accept()


class TagRuleDialog(QDialog):
    """Dialog to create a Tag Rule: When ALL condition tags are present -> also add target tag(s)."""

    def __init__(self, parent, tag_library: TagLibrary, initial_when_tag: str = None, existing_rule: dict = None):
        super().__init__(parent)
        self.setWindowTitle("Edit Tag Rule (Linked Tags)" if existing_rule else "Add Tag Rule (Linked Tags)")
        self.setMinimumSize(680, 460)
        self.resize(700, 470)
        self.tag_library = tag_library
        self.when_tags = []
        self.add_tags = []
        self.result_when = []
        self.result_add = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        desc = QLabel(
            "When <b>ALL</b> condition tags are detected on an image, automatically add the target tag(s) "
            "while keeping the original tags."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(desc)

        # Build autocomplete suggestions from approved tags
        win = parent.window() if hasattr(parent, "window") else parent
        adv_enabled = getattr(parent, "advanced_tags_enabled", getattr(win, "advanced_tags_enabled", True))
        suggestions = []
        for _, tags_dict in self.tag_library.approved.items():
            for t in tags_dict:
                if adv_enabled or not self.tag_library.is_advanced(t):
                    suggestions.append(format_tag(t))
        suggestions = sorted(set(suggestions), key=str.lower)

        # Section 1: When ALL of these tags are present
        when_lbl = QLabel("<b>1. When image has ALL of these tags:</b>")
        when_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        layout.addWidget(when_lbl)

        when_row = QHBoxLayout()
        when_row.setSpacing(6)
        self.when_input = self._make_tag_input("Type condition tag (Tab / Enter to add)...", suggestions)
        self.when_input.tag_submitted.connect(lambda t: self._add_chip_tag(t, is_when=True))
        when_row.addWidget(self.when_input, stretch=1)

        when_add_btn = QPushButton("+ Add")
        when_add_btn.setFixedHeight(26)
        when_add_btn.clicked.connect(self.when_input._submit)
        when_row.addWidget(when_add_btn)
        layout.addLayout(when_row)

        self.when_chips = FlowContainer(margin=2, spacing=5)
        layout.addWidget(self.when_chips)

        # Section 2: Also add these tags (existing or brand new)
        add_lbl = QLabel("<b>2. Also add these tag(s)</b> <span style='color:#8b949e; font-size:11px;'>(pick existing or type a new tag name)</span>:")
        add_lbl.setStyleSheet("color: #3fb950; font-size: 12px;")
        layout.addWidget(add_lbl)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self.add_input = self._make_tag_input("Existing or new tag name...", suggestions)
        self.add_input.tag_submitted.connect(lambda t: self._add_chip_tag(t, is_when=False))
        add_row.addWidget(self.add_input, stretch=2)

        self.target_cat_combo = QComboBox()
        self.target_cat_combo.addItems(sorted(self.tag_library.approved.keys()) or ["General"])
        self.target_cat_combo.setToolTip("Category used if the target tag is new to the library")
        add_row.addWidget(self.target_cat_combo, stretch=1)

        target_add_btn = QPushButton("+ Add")
        target_add_btn.setFixedHeight(26)
        target_add_btn.clicked.connect(self.add_input._submit)
        add_row.addWidget(target_add_btn)
        layout.addLayout(add_row)

        self.add_chips = FlowContainer(margin=2, spacing=5)
        layout.addWidget(self.add_chips)

        self.rule_adv_chk = QCheckBox("◆ Mark as Advanced Rule (hidden & disabled when Advanced is OFF)")
        self.rule_adv_chk.setStyleSheet("color: #f85149; font-weight: 600; font-size: 11px;")
        layout.addWidget(self.rule_adv_chk)
        self.result_advanced = False

        layout.addStretch()

        # Bottom buttons
        btn_row = QHBoxLayout()
        test_prompts_btn = QPushButton("🧪 Test Prompts")
        test_prompts_btn.setToolTip("Test these prompts against sample images and tweak wording")
        test_prompts_btn.clicked.connect(self._on_test_prompts)
        btn_row.addWidget(test_prompts_btn)
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self.save_btn = QPushButton("✓ Save Rule")
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 16px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
            QPushButton:disabled { background-color: #21262d; color: #484f58; }
        """)
        self.save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self.save_btn)
        layout.addLayout(btn_row)

        if existing_rule:
            for w in existing_rule.get("when", []):
                self._add_chip_tag(w, is_when=True)
            for a in existing_rule.get("add", []):
                self._add_chip_tag(a, is_when=False)
            self.rule_adv_chk.setChecked(bool(existing_rule.get("advanced", False)))
        elif initial_when_tag:
            self._add_chip_tag(initial_when_tag, is_when=True)
        self._refresh_chips()

    def _make_tag_input(self, placeholder: str, suggestions: list) -> "TagInputLineEdit":
        edit = TagInputLineEdit()
        edit.setPlaceholderText(placeholder)
        comp = QCompleter(suggestions, edit)
        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        comp.setFilterMode(Qt.MatchFlag.MatchContains)
        comp.popup().setStyleSheet("""
            QListView {
                background-color: #161b22;
                color: #e6edf3;
                border: 1px solid #30363d;
                selection-background-color: #1f6feb;
                selection-color: #ffffff;
                font-size: 11px;
                padding: 2px;
            }
        """)
        edit.setCompleter(comp)
        return edit

    def _add_chip_tag(self, raw_tag: str, is_when: bool):
        norm = self.tag_library.normalize(raw_tag)
        if not norm:
            return
        status, final_tag, _ = self.tag_library.get_status(raw_tag)
        if status == "approved":
            norm = self.tag_library.normalize(final_tag)
        target_list = self.when_tags if is_when else self.add_tags
        if norm not in target_list:
            target_list.append(norm)
        self._refresh_chips()

    def _remove_chip_tag(self, norm: str, is_when: bool):
        target_list = self.when_tags if is_when else self.add_tags
        if norm in target_list:
            target_list.remove(norm)
        self._refresh_chips()

    def _refresh_chips(self):
        for container, items, is_when, color in (
            (self.when_chips, self.when_tags, True, "#58a6ff"),
            (self.add_chips, self.add_tags, False, "#3fb950"),
        ):
            while container.flow.count():
                w = container.flow.takeAt(0).widget()
                if w:
                    w.deleteLater()
            for norm in items:
                btn = QPushButton(f"{format_tag(norm)}  ✕")
                btn.setStyleSheet(f"""
                    QPushButton {{
                        background-color: #21262d;
                        color: {color};
                        border: 1px solid {color};
                        border-radius: 4px;
                        padding: 2px 8px;
                        font-family: Consolas;
                        font-size: 11px;
                    }}
                    QPushButton:hover {{ background-color: rgba(248, 81, 73, 0.2); color: #f85149; border-color: #f85149; }}
                """)
                btn.clicked.connect(lambda _, t=norm, w_flag=is_when: self._remove_chip_tag(t, w_flag))
                container.addWidget(btn)

    def _on_test_prompts(self):
        cur_opts = [
            {"tag": te.text().strip(), "prompt": pe.text().strip()}
            for te, pe in self.option_rows
            if te.text().strip() or pe.text().strip()
        ]
        cur_gate = {
            "yes_prompt": self.gate_yes_input.text().strip(),
            "no_prompt": self.gate_no_input.text().strip(),
        }
        dlg = ClipPromptTesterDialog(self, options=cur_opts, gate_check=cur_gate, apply_mode=True)
        if dlg.exec() and dlg.applied_options:
            for i in reversed(range(self.options_layout.count())):
                item = self.options_layout.takeAt(i)
                if item.layout():
                    while item.layout().count():
                        w = item.layout().takeAt(0).widget()
                        if w:
                            w.deleteLater()
            self.option_rows.clear()
            for opt in dlg.applied_options:
                self._add_option_row("Tag name (blank = no tag)", "CLIP prompt description...", opt.get("tag", ""), opt.get("prompt", ""))
            if dlg.applied_gate:
                self.gate_yes_input.setText(dlg.applied_gate.get("yes_prompt", ""))
                self.gate_no_input.setText(dlg.applied_gate.get("no_prompt", ""))

    def _on_save(self):
        if self.when_input.text().strip():
            self.when_input._submit()
        if self.add_input.text().strip():
            self.add_input._submit()
        if not self.when_tags or not self.add_tags:
            QMessageBox.warning(self, "Incomplete Rule", "Please enter at least one condition tag and one target tag.")
            return
        cat = self.target_cat_combo.currentText() or "General"
        for t in self.add_tags:
            if not self.tag_library.get_tag_category(t):
                self.tag_library.approve_tag(t, cat)
        self.result_when = list(self.when_tags)
        self.result_add = list(self.add_tags)
        self.result_advanced = self.rule_adv_chk.isChecked()
        self.accept()


class MultiTagLineEdit(QLineEdit):
    """QLineEdit supporting comma-separated tag autocomplete from the tag library."""

    def __init__(self, suggestions: list, parent=None):
        super().__init__(parent)
        self._completer = QCompleter(suggestions, self)
        self._completer.setWidget(self)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.popup().setStyleSheet("""
            QListView {
                background-color: #161b22;
                color: #e6edf3;
                border: 1px solid #30363d;
                selection-background-color: #1f6feb;
                selection-color: #ffffff;
                font-size: 11px;
                padding: 2px;
            }
        """)
        self._completer.activated[str].connect(self._insert_completion)
        self.textEdited.connect(self._on_text_edited)

    def _on_text_edited(self, text: str):
        _, _, token = text.rpartition(",")
        prefix = token.lstrip()
        if not prefix:
            self._completer.popup().hide()
            return
        self._completer.setCompletionPrefix(prefix)
        popup = self._completer.popup()
        popup.setCurrentIndex(self._completer.completionModel().index(0, 0))
        cr = self.cursorRect()
        cr.setWidth(max(220, self.width() // 2))
        self._completer.complete(cr)

    def _insert_completion(self, completion: str):
        head, sep, _ = self.text().rpartition(",")
        if sep:
            new_text = f"{head.rstrip()}, {completion}, "
        else:
            new_text = f"{completion}, "
        self.setText(new_text)
        self.setCursorPosition(len(new_text))

    def keyPressEvent(self, event):
        if self._completer.popup().isVisible():
            if event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return, Qt.Key.Key_Tab):
                idx = self._completer.popup().currentIndex()
                if idx.isValid():
                    self._insert_completion(idx.data())
                    self._completer.popup().hide()
                    event.accept()
                    return
            elif event.key() == Qt.Key.Key_Escape:
                self._completer.popup().hide()
                event.accept()
                return
        super().keyPressEvent(event)


class ClipPromptTesterDialog(QDialog):
    """Interactive sandbox to test CLIP prompt wordings across one or more images."""

    def __init__(self, parent=None, options: list = None, gate_check: dict = None, threshold: float = 0.65, clip_engine: ClipAttributeEngine = None, apply_mode: bool = False):
        super().__init__(parent)
        self.setWindowTitle("CLIP Prompt Tester")
        self.setMinimumSize(860, 620)
        self.resize(920, 660)
        self.setAcceptDrops(True)
        self.apply_mode = apply_mode
        self.applied_options = None
        self.applied_gate = None

        win = parent.window() if parent and hasattr(parent, "window") else None
        self.clip_engine = clip_engine or getattr(win, "clip_engine", None) or ClipAttributeEngine()
        self._embed_cache = {}
        self._thumb_cache = {}
        self.image_paths = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        desc = QLabel(
            "Test competing CLIP prompts against sample photos to find the clearest wording. "
            "Image embeddings are cached after the first run so tweaking prompts re-scores instantly."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(desc)

        # Test Images row
        img_hdr = QHBoxLayout()
        img_lbl = QLabel("<b>Test Images (drag &amp; drop photos here):</b>")
        img_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        img_hdr.addWidget(img_lbl)
        img_hdr.addStretch()

        sel_path = getattr(win, "selected_path", None)
        add_cur_btn = QPushButton("📌 Use Selected Photo")
        add_cur_btn.setEnabled(bool(sel_path))
        add_cur_btn.clicked.connect(lambda: self._add_images([sel_path]) if sel_path else None)
        img_hdr.addWidget(add_cur_btn)

        add_imgs_btn = QPushButton("➕ Add Image(s)...")
        add_imgs_btn.clicked.connect(self._browse_images)
        img_hdr.addWidget(add_imgs_btn)

        clear_imgs_btn = QPushButton("Clear")
        clear_imgs_btn.clicked.connect(self._clear_images)
        img_hdr.addWidget(clear_imgs_btn)
        layout.addLayout(img_hdr)

        self.images_list = QListWidget()
        self.images_list.setAcceptDrops(False)
        self.images_list.setIconSize(QSize(40, 40))
        self.images_list.setMaximumHeight(124)
        self.images_list.setStyleSheet("""
            QListWidget {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px;
                color: #e6edf3;
                font-size: 11px;
            }
        """)
        layout.addWidget(self.images_list)

        # Optional Gate Check
        gate_lbl = QLabel("<b>Optional Pre-Check Gate:</b>")
        gate_lbl.setStyleSheet("color: #d29922; font-size: 12px;")
        layout.addWidget(gate_lbl)
        gate_row = QHBoxLayout()
        gate_row.setSpacing(6)
        self.gate_yes_edit = QLineEdit((gate_check or {}).get("yes_prompt", ""))
        self.gate_yes_edit.setPlaceholderText("Pass prompt (optional)")
        self.gate_no_edit = QLineEdit((gate_check or {}).get("no_prompt", ""))
        self.gate_no_edit.setPlaceholderText("Fail prompt (optional)")
        gate_row.addWidget(self.gate_yes_edit, stretch=1)
        gate_row.addWidget(self.gate_no_edit, stretch=1)
        layout.addLayout(gate_row)

        # Prompts to compare
        p_hdr = QHBoxLayout()
        p_lbl = QLabel("<b>Prompts to Compare (softmaxed to 100%):</b>")
        p_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        p_hdr.addWidget(p_lbl)
        p_hdr.addStretch()
        p_hdr.addWidget(QLabel("Threshold:"))
        self.thresh_combo = QComboBox()
        for val in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            self.thresh_combo.addItem(f"{int(val * 100)}%", val)
        t_idx = self.thresh_combo.findData(round(float(threshold), 2))
        self.thresh_combo.setCurrentIndex(t_idx if t_idx >= 0 else 3)
        p_hdr.addWidget(self.thresh_combo)
        add_p_btn = QPushButton("➕ Add Prompt")
        add_p_btn.clicked.connect(lambda: self._add_prompt_row("", ""))
        p_hdr.addWidget(add_p_btn)
        layout.addLayout(p_hdr)

        self.prompts_container = QWidget()
        self.prompts_layout = QVBoxLayout(self.prompts_container)
        self.prompts_layout.setContentsMargins(0, 0, 0, 0)
        self.prompts_layout.setSpacing(6)
        layout.addWidget(self.prompts_container)

        self.prompt_rows = []
        if options:
            for opt in options:
                self._add_prompt_row(opt.get("tag", ""), opt.get("prompt", ""))
        else:
            self._add_prompt_row("golden_hour", "a warm outdoor photo bathed in golden hour sunlight")
            self._add_prompt_row("", "an outdoor photo under cool, overcast cloudy skies")

        # Run button + Results
        run_row = QHBoxLayout()
        self.run_btn = QPushButton("⚡ Run CLIP Test")
        self.run_btn.setStyleSheet("""
            QPushButton {
                background-color: #1f6feb;
                color: #ffffff;
                font-weight: 600;
                padding: 7px 18px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #388bfd; }
        """)
        self.run_btn.clicked.connect(self._run_test)
        run_row.addWidget(self.run_btn)
        self.status_lbl = QLabel("")
        self.status_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        run_row.addWidget(self.status_lbl, stretch=1)
        layout.addLayout(run_row)

        self.results_box = QTextBrowser()
        self.results_box.setStyleSheet("""
            QTextBrowser {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 8px;
                color: #e6edf3;
                font-size: 12px;
            }
        """)
        self.results_box.setHtml("<span style='color:#8b949e;'>Add one or more images and click <b>⚡ Run CLIP Test</b> to see scores.</span>")
        layout.addWidget(self.results_box, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        if self.apply_mode:
            apply_btn = QPushButton("✓ Apply Prompts to Rule")
            apply_btn.setStyleSheet("""
                QPushButton {
                    background-color: #238636;
                    color: #ffffff;
                    font-weight: 600;
                    padding: 6px 16px;
                    border-radius: 6px;
                    border: none;
                }
                QPushButton:hover { background-color: #2ea043; }
            """)
            apply_btn.clicked.connect(self._apply_and_close)
            btn_row.addWidget(apply_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        if sel_path:
            self._add_images([sel_path])

    def _add_prompt_row(self, tag_val: str = "", prompt_val: str = ""):
        row = QHBoxLayout()
        row.setSpacing(6)
        tag_edit = QLineEdit(tag_val)
        tag_edit.setPlaceholderText("Label / tag (blank = (no tag))")
        prompt_edit = QLineEdit(prompt_val)
        prompt_edit.setPlaceholderText("CLIP prompt description...")
        row.addWidget(tag_edit, stretch=1)
        row.addWidget(prompt_edit, stretch=3)
        self.prompts_layout.addLayout(row)
        self.prompt_rows.append((tag_edit, prompt_edit))

    def _browse_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Test Image(s)", "", "Images (*.jpg *.jpeg *.png *.webp *.bmp);;All Files (*.*)"
        )
        if files:
            self._add_images(files)

    def _get_thumb_assets(self, path: str):
        if path in self._thumb_cache:
            return self._thumb_cache[path]
        icon = QIcon()
        data_uri = ""
        try:
            import base64, io
            from PIL import Image, ImageOps
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im) or im
                im = im.convert("RGB")
                im.thumbnail((64, 64), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=85)
                raw = buf.getvalue()
                data_uri = "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")
                pm = QPixmap()
                pm.loadFromData(raw, "JPEG")
                icon = QIcon(pm.scaled(40, 40, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        except Exception:
            pm = QPixmap(path)
            if not pm.isNull():
                icon = QIcon(pm.scaled(40, 40, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        self._thumb_cache[path] = (icon, data_uri)
        return icon, data_uri

    def _add_images(self, paths: list):
        for p in paths:
            if p and p not in self.image_paths and os.path.exists(p):
                self.image_paths.append(p)
                icon, _ = self._get_thumb_assets(p)
                item = QListWidgetItem(icon, f"{Path(p).name}   —   {p}")
                item.setData(Qt.ItemDataRole.UserRole, p)
                self.images_list.addItem(item)

    def _clear_images(self):
        self.image_paths.clear()
        self.images_list.clear()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event):
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
        dropped = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_file() and p.suffix.lower() in exts:
                dropped.append(str(p))
            elif p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in exts:
                        dropped.append(str(child))
        if dropped:
            self._add_images(dropped)
            event.acceptProposedAction()
        else:
            event.ignore()

    def _run_test(self):
        if not self.image_paths:
            QMessageBox.warning(self, "No Images", "Please add at least one test image.")
            return
        options = []
        for tag_edit, prompt_edit in self.prompt_rows:
            p = prompt_edit.text().strip()
            if p:
                options.append({"tag": tag_edit.text().strip(), "prompt": p})
        if not options:
            QMessageBox.warning(self, "No Prompts", "Please enter at least one CLIP prompt.")
            return

        threshold = float(self.thresh_combo.currentData() or 0.65)
        gate_yes = self.gate_yes_edit.text().strip()
        gate_no = self.gate_no_edit.text().strip() or "a general photo"

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.status_lbl.setText("Running CLIP...")
        QApplication.processEvents()
        try:
            import numpy as np
            self.clip_engine.ensure_loaded()
            prompts = [o["prompt"] for o in options]
            single_mode = len(prompts) == 1
            if single_mode:
                prompts.append("a general photo")
            text_embeds = self.clip_engine._encode_texts(prompts)
            labels = [(o["tag"] or "(no tag)") for o in options]

            gate_embeds = self.clip_engine._encode_texts([gate_yes, gate_no]) if gate_yes else None

            html_parts = []
            for p in self.image_paths:
                if p not in self._embed_cache:
                    px = self.clip_engine._preprocess_image(p)
                    emb = self.clip_engine.vis_sess.run(None, {"pixel_values": px})[0]
                    emb = emb / np.linalg.norm(emb, axis=-1, keepdims=True)
                    self._embed_cache[p] = emb
                img_embed = self._embed_cache[p]

                gate_html = ""
                if gate_embeds is not None:
                    gl = (img_embed @ gate_embeds.T)[0] * 100.0
                    ge = np.exp(gl - np.max(gl))
                    gp = ge / ge.sum()
                    gs = float(gp[0])
                    passed_g = gs >= threshold
                    gcol = "#3fb950" if passed_g else "#f0883e"
                    gtxt = f"Gate {'✓' if passed_g else '✗'}: {gs*100:.1f}% vs {float(gp[1])*100:.1f}%"
                    gate_html = f" &nbsp;<span style='color:{gcol}; font-weight:600;'>[{gtxt}]</span>"

                logits = (img_embed @ text_embeds.T)[0] * 100.0
                exp = np.exp(logits - np.max(logits))
                probs = exp / exp.sum()
                if single_mode:
                    scores = [(labels[0], float(probs[0]))]
                else:
                    scores = [(labels[i], float(probs[i])) for i in range(len(options))]
                scores.sort(key=lambda x: x[1], reverse=True)

                best_lbl, best_sc = scores[0]
                passed = best_lbl != "(no tag)" and best_sc >= threshold
                score_badges = []
                for lbl, sc in scores:
                    is_win = (lbl == best_lbl and passed)
                    col = "#3fb950" if is_win else ("#f0883e" if lbl == best_lbl else "#8b949e")
                    score_badges.append(f"<span style='color:{col}; font-weight:600;'>{lbl}: {sc*100:.1f}%</span>")
                _, thumb_uri = self._get_thumb_assets(p)
                thumb_cell = f"<td width='70' valign='middle'><img src='{thumb_uri}' style='border-radius:4px;'></td>" if thumb_uri else ""
                html_parts.append(
                    f"<div style='margin-bottom:8px; padding:6px 8px; background:#161b22; border:1px solid #21262d; border-radius:6px;'>"
                    f"<table cellspacing='0' cellpadding='2'><tr>{thumb_cell}"
                    f"<td valign='middle'><b style='color:#e6edf3;'>{Path(p).name}</b>{gate_html}<br>"
                    f"{' &nbsp;|&nbsp; '.join(score_badges)}</td></tr></table></div>"
                )

            self.results_box.setHtml("".join(html_parts))
            self.status_lbl.setText(f"Tested {len(self.image_paths)} image(s) ✓")
        except Exception as e:
            self.results_box.setHtml(f"<span style='color:#f85149;'>Error: {e}</span>")
            self.status_lbl.setText("Test failed")
        finally:
            QApplication.restoreOverrideCursor()

    def _apply_and_close(self):
        self.applied_options = [
            {"tag": te.text().strip(), "prompt": pe.text().strip()}
            for te, pe in self.prompt_rows
            if pe.text().strip()
        ]
        self.applied_gate = {
            "yes_prompt": self.gate_yes_edit.text().strip(),
            "no_prompt": self.gate_no_edit.text().strip(),
        }
        self.accept()


class AttributeGroupDialog(QDialog):
    """Dialog to create or edit a CLIP custom attribute group (competing tag + prompt options)."""

    def __init__(self, parent, tag_library: TagLibrary, existing_group: dict = None):
        super().__init__(parent)
        self.existing_group = existing_group
        self.setWindowTitle("Edit Custom Attribute Group (CLIP)" if existing_group else "Add Custom Attribute Group (CLIP)")
        self.setMinimumSize(780, 520)
        self.resize(840, 540)
        self.tag_library = tag_library
        self.result_group = None

        win = parent.window() if hasattr(parent, "window") else parent
        adv_enabled = getattr(parent, "advanced_tags_enabled", getattr(win, "advanced_tags_enabled", True))
        suggestions = []
        for _, tags_dict in self.tag_library.approved.items():
            for t in tags_dict:
                if adv_enabled or not self.tag_library.is_advanced(t):
                    suggestions.append(format_tag(t))
        self._tag_suggestions = sorted(set(suggestions), key=str.lower)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        desc = QLabel(
            "Define competing attributes (e.g. <b>golden_hour</b> vs <b>overcast</b>, or <b>night</b> vs <b>daytime</b>). "
            "CLIP scores each prompt against the image and emits the winning tag if it passes the threshold."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #8b949e; font-size: 12px;")
        layout.addWidget(desc)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Group Name:"))
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("e.g. Lighting, Time of Day, Weather, Mood...")
        name_row.addWidget(self.name_input, stretch=2)

        name_row.addWidget(QLabel("Category:"))
        self.cat_combo = QComboBox()
        self.cat_combo.addItems(sorted(self.tag_library.approved.keys()) or ["General"])
        self.cat_combo.setToolTip("New tags are automatically approved into this category")
        name_row.addWidget(self.cat_combo, stretch=1)
        layout.addLayout(name_row)

        when_hdr = QHBoxLayout()
        when_lbl = QLabel("<b>Trigger Conditions (OR within a row, AND between rows):</b>")
        when_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        when_hdr.addWidget(when_lbl)
        when_hdr.addStretch()
        add_and_btn = QPushButton("➕ Add AND Condition")
        add_and_btn.setToolTip("Require at least one tag from this row AND at least one tag from each additional row")
        add_and_btn.clicked.connect(lambda: self._add_when_row())
        when_hdr.addWidget(add_and_btn)
        layout.addLayout(when_hdr)

        self.when_container = QWidget()
        self.when_layout = QVBoxLayout(self.when_container)
        self.when_layout.setContentsMargins(0, 0, 0, 0)
        self.when_layout.setSpacing(6)
        layout.addWidget(self.when_container)
        self.when_rows = []

        nor_row = QHBoxLayout()
        nor_row.setSpacing(6)
        nor_lbl = QLabel("NOR (skip):")
        nor_lbl.setFixedWidth(74)
        nor_lbl.setStyleSheet("color: #f85149; font-weight: 600;")
        self.exclude_input = MultiTagLineEdit(self._tag_suggestions)
        self.exclude_input.setPlaceholderText("Optional: e.g. monochrome, night, indoor (skip if ANY matches)")
        self.exclude_input.setToolTip("Comma-separated tags (NOR): if ANY of these tags is detected, do NOT run this check")
        nor_row.addWidget(nor_lbl)
        nor_row.addWidget(self.exclude_input, stretch=1)
        layout.addLayout(nor_row)

        rep_row = QHBoxLayout()
        rep_row.setSpacing(6)
        rep_lbl = QLabel("Replace tag:")
        rep_lbl.setFixedWidth(74)
        rep_lbl.setStyleSheet("color: #d29922; font-weight: 600;")
        self.replace_input = MultiTagLineEdit(self._tag_suggestions)
        self.replace_input.setPlaceholderText("Optional: e.g. man (remove these tags if CLIP picks a winning tag)")
        self.replace_input.setToolTip("Comma-separated tags to remove and replace with the winning tag when CLIP passes")
        rep_row.addWidget(rep_lbl)
        rep_row.addWidget(self.replace_input, stretch=1)
        layout.addLayout(rep_row)

        gate_lbl = QLabel("<b>Pre-Check Gate (optional — must pass before main options run):</b>")
        gate_lbl.setStyleSheet("color: #d29922; font-size: 12px;")
        layout.addWidget(gate_lbl)

        gate_row = QHBoxLayout()
        gate_row.setSpacing(6)
        self.gate_yes_input = QLineEdit()
        self.gate_yes_input.setPlaceholderText("Pass prompt (e.g. an outdoor photo taken during daytime)")
        self.gate_yes_input.setToolTip("Optional: CLIP must score this prompt >= threshold vs the Fail prompt before checking Options")
        self.gate_no_input = QLineEdit()
        self.gate_no_input.setPlaceholderText("Fail prompt (e.g. an indoor photo or dark nighttime scene)")
        self.gate_no_input.setToolTip("Optional contrasting prompt for the Pre-Check Gate (leave blank for 'a general photo')")
        gate_row.addWidget(self.gate_yes_input, stretch=1)
        gate_row.addWidget(self.gate_no_input, stretch=1)
        layout.addLayout(gate_row)

        opts_lbl = QLabel("<b>Options (Tag → Descriptive CLIP Prompt):</b>")
        opts_lbl.setStyleSheet("color: #58a6ff; font-size: 12px;")
        layout.addWidget(opts_lbl)

        self.options_container = QWidget()
        self.options_layout = QVBoxLayout(self.options_container)
        self.options_layout.setContentsMargins(0, 0, 0, 0)
        self.options_layout.setSpacing(6)
        layout.addWidget(self.options_container)

        self.option_rows = []
        if existing_group:
            self.name_input.setText(existing_group.get("name", ""))
            raw_when = existing_group.get("when_tags", [])
            if raw_when and all(isinstance(x, str) for x in raw_when):
                when_groups = [raw_when]
            else:
                when_groups = [g for g in raw_when if isinstance(g, (list, tuple)) and g]
            if when_groups:
                for wg in when_groups:
                    self._add_when_row(", ".join(format_tag(w) for w in wg))
            else:
                self._add_when_row()
            self.exclude_input.setText(", ".join(format_tag(w) for w in existing_group.get("exclude_tags", [])))
            self.replace_input.setText(", ".join(format_tag(w) for w in existing_group.get("replace_tags", [])))
            gate = existing_group.get("gate_check") or {}
            if isinstance(gate, dict):
                self.gate_yes_input.setText(gate.get("yes_prompt", ""))
                self.gate_no_input.setText(gate.get("no_prompt", ""))
            for opt in existing_group.get("options", []):
                self._add_option_row("Tag name...", "CLIP prompt description...", opt.get("tag", ""), opt.get("prompt", ""))
            if not self.option_rows:
                self._add_option_row("Tag name...", "CLIP prompt description...")
        else:
            self._add_when_row()
            self._add_option_row("e.g. golden_hour (or blank = no tag)", "e.g. a warm outdoor photo bathed in golden hour sunlight")
            self._add_option_row("e.g. overcast (or blank = no tag)", "e.g. an outdoor photo under cool, overcast cloudy skies")

        add_opt_btn = QPushButton("➕ Add Another Option")
        add_opt_btn.clicked.connect(lambda: self._add_option_row("Tag name...", "CLIP prompt description..."))
        layout.addWidget(add_opt_btn, alignment=Qt.AlignmentFlag.AlignLeft)

        self.attr_adv_chk = QCheckBox("◆ Mark as Advanced Attribute (hidden & disabled when Advanced is OFF)")
        self.attr_adv_chk.setStyleSheet("color: #f85149; font-weight: 600; font-size: 11px;")
        if existing_group:
            self.attr_adv_chk.setChecked(bool(existing_group.get("advanced", False)))
        layout.addWidget(self.attr_adv_chk)

        layout.addStretch()

        btn_row = QHBoxLayout()
        test_prompts_btn = QPushButton("🧪 Test Prompts")
        test_prompts_btn.setToolTip("Test these prompts against sample images and tweak wording")
        test_prompts_btn.clicked.connect(self._on_test_prompts)
        btn_row.addWidget(test_prompts_btn)
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("✓ Save Attribute Group")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 16px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
        """)
        save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _add_when_row(self, text: str = ""):
        row_widget = QWidget()
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        is_first = len(self.when_rows) == 0
        lbl = QLabel("Any of:" if is_first else "AND any of:")
        lbl.setFixedWidth(74)
        lbl.setStyleSheet("color: #58a6ff; font-weight: 600;" if not is_first else "color: #c9d1d9;")
        edit = MultiTagLineEdit(self._tag_suggestions)
        edit.setText(text)
        edit.setPlaceholderText(
            "Optional: e.g. outdoor, sky, landscape (blank = always run)"
            if is_first
            else "e.g. sunlight, clouds (at least one must also match)"
        )
        edit.setToolTip("Comma-separated tags (OR). Every non-empty row must have at least one match (AND).")
        row.addWidget(lbl)
        row.addWidget(edit, stretch=1)
        if not is_first:
            rm_btn = QPushButton("✕")
            rm_btn.setFixedWidth(28)
            rm_btn.setToolTip("Remove this AND condition")
            rm_btn.clicked.connect(lambda: self._remove_when_row(row_widget, edit))
            row.addWidget(rm_btn)
        self.when_layout.addWidget(row_widget)
        self.when_rows.append((row_widget, edit))

    def _remove_when_row(self, row_widget: QWidget, edit: QLineEdit):
        self.when_rows = [(w, e) for (w, e) in self.when_rows if w is not row_widget]
        self.when_layout.removeWidget(row_widget)
        row_widget.deleteLater()

    def _add_option_row(self, tag_ph: str, prompt_ph: str, tag_val: str = "", prompt_val: str = ""):
        row = QHBoxLayout()
        row.setSpacing(6)
        tag_edit = QLineEdit(tag_val)
        tag_edit.setPlaceholderText(tag_ph or "Tag name (blank = no tag)")
        tag_edit.setToolTip("Leave blank to use this prompt only as a negative/comparison query (emits no tag if it wins)")
        opt_comp = QCompleter(self._tag_suggestions, tag_edit)
        opt_comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        opt_comp.setFilterMode(Qt.MatchFlag.MatchContains)
        opt_comp.popup().setStyleSheet("""
            QListView {
                background-color: #161b22;
                color: #e6edf3;
                border: 1px solid #30363d;
                selection-background-color: #1f6feb;
                selection-color: #ffffff;
                font-size: 11px;
                padding: 2px;
            }
        """)
        tag_edit.setCompleter(opt_comp)
        prompt_edit = QLineEdit(prompt_val)
        prompt_edit.setPlaceholderText(prompt_ph)
        row.addWidget(tag_edit, stretch=1)
        row.addWidget(prompt_edit, stretch=2)
        self.options_layout.addLayout(row)
        self.option_rows.append((tag_edit, prompt_edit))

    def _on_test_prompts(self):
        cur_opts = [
            {"tag": te.text().strip(), "prompt": pe.text().strip()}
            for te, pe in self.option_rows
            if te.text().strip() or pe.text().strip()
        ]
        cur_gate = {
            "yes_prompt": self.gate_yes_input.text().strip(),
            "no_prompt": self.gate_no_input.text().strip(),
        }
        dlg = ClipPromptTesterDialog(self, options=cur_opts, gate_check=cur_gate, apply_mode=True)
        if dlg.exec() and dlg.applied_options:
            for i in reversed(range(self.options_layout.count())):
                item = self.options_layout.takeAt(i)
                if item.layout():
                    while item.layout().count():
                        w = item.layout().takeAt(0).widget()
                        if w:
                            w.deleteLater()
            self.option_rows.clear()
            for opt in dlg.applied_options:
                self._add_option_row("Tag name (blank = no tag)", "CLIP prompt description...", opt.get("tag", ""), opt.get("prompt", ""))
            if dlg.applied_gate:
                self.gate_yes_input.setText(dlg.applied_gate.get("yes_prompt", ""))
                self.gate_no_input.setText(dlg.applied_gate.get("no_prompt", ""))

    def _on_save(self):
        name = self.name_input.text().strip() or "Custom Attribute"
        cat = self.cat_combo.currentText() or "General"
        options = []
        for tag_edit, prompt_edit in self.option_rows:
            t = self.tag_library.normalize(tag_edit.text())
            p = prompt_edit.text().strip()
            if p:
                options.append({"tag": t, "prompt": p})
                if t and not self.tag_library.get_tag_category(t):
                    self.tag_library.approve_tag(t, cat)
        if not options or not any(o["tag"] for o in options):
            QMessageBox.warning(self, "Incomplete", "Please enter at least one option with a tag name and prompt.")
            return
        or_groups = []
        for _, edit in self.when_rows:
            tags = [
                self.tag_library.normalize(w)
                for w in edit.text().split(",")
                if w.strip()
            ]
            tags = [t for t in tags if t]
            if tags:
                or_groups.append(tags)
        if not or_groups:
            when_tags = []
        elif len(or_groups) == 1:
            when_tags = or_groups[0]
        else:
            when_tags = or_groups
        exclude_tags = [
            self.tag_library.normalize(w)
            for w in self.exclude_input.text().split(",")
            if w.strip()
        ]
        exclude_tags = [t for t in exclude_tags if t]
        replace_tags = [
            self.tag_library.normalize(w)
            for w in self.replace_input.text().split(",")
            if w.strip()
        ]
        replace_tags = [t for t in replace_tags if t]
        enabled_state = self.existing_group.get("enabled", True) if self.existing_group else True
        self.result_group = {"name": name, "enabled": enabled_state, "when_tags": when_tags, "options": options}
        if exclude_tags:
            self.result_group["exclude_tags"] = exclude_tags
        if replace_tags:
            self.result_group["replace_tags"] = replace_tags
        gate_yes = self.gate_yes_input.text().strip()
        gate_no = self.gate_no_input.text().strip()
        if gate_yes:
            self.result_group["gate_check"] = {"yes_prompt": gate_yes, "no_prompt": gate_no}
        if self.attr_adv_chk.isChecked():
            self.result_group["advanced"] = True
        self.accept()


# ── Inline Category Picker Popup ─────────────────────────────────────────────

class CategoryPickerPopup(QDialog):
    """Clean borderless category picker popup positioned near the tag."""

    def __init__(self, parent, tag: str, categories: list, pos: QPoint, tag_library: TagLibrary = None, title: str = None):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.result_category = None
        self.result_alias_target = None
        self.tag_library = tag_library
        self.tag = tag
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)

        container = QFrame()
        container.setObjectName("container")
        container.setStyleSheet("""
            #container {
                background-color: #161b22;
                border: 1px solid #58a6ff;
                border-radius: 8px;
            }
        """)
        c_layout = QVBoxLayout(container)
        c_layout.setContentsMargins(8, 8, 8, 8)
        c_layout.setSpacing(4)

        header_text = title if title else f"Category for: {format_tag(tag)}"
        header = QLabel(header_text)
        header.setStyleSheet("color: #58a6ff; font-weight: bold; font-size: 11px;")
        c_layout.addWidget(header)

        for cat in categories:
            btn = QPushButton(cat)
            btn.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    color: #e6edf3;
                    border: none;
                    text-align: left;
                    padding: 6px 10px;
                    border-radius: 4px;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: rgba(31, 111, 235, 0.2);
                    color: #58a6ff;
                }
            """)
            btn.clicked.connect(lambda _, c=cat: self._select(c))
            c_layout.addWidget(btn)

        if self.tag_library:
            divider = QFrame()
            divider.setFrameShape(QFrame.Shape.HLine)
            divider.setStyleSheet("color: #30363d; margin: 4px 0;")
            c_layout.addWidget(divider)

            new_cat_btn = QPushButton("+ New Category...")
            new_cat_btn.setStyleSheet("""
                QPushButton {
                    background-color: transparent;
                    color: #3fb950;
                    border: none;
                    text-align: left;
                    padding: 5px 10px;
                    border-radius: 4px;
                    font-size: 11px;
                    font-weight: 600;
                }
                QPushButton:hover {
                    background-color: rgba(35, 134, 54, 0.2);
                    color: #3fb950;
                }
            """)
            new_cat_btn.clicked.connect(self._create_new_category)
            c_layout.addWidget(new_cat_btn)

            alias_btn = QPushButton("↔ Alias to Existing Tag...")
            alias_btn.setStyleSheet("""
                QPushButton {
                    background-color: rgba(31, 111, 235, 0.13);
                    color: #58a6ff;
                    border: 1px solid rgba(31, 111, 235, 0.4);
                    text-align: left;
                    padding: 6px 10px;
                    border-radius: 4px;
                    font-size: 11px;
                    font-weight: 600;
                }
                QPushButton:hover {
                    background-color: #1f6feb;
                    color: #ffffff;
                }
            """)
            alias_btn.clicked.connect(self._open_alias_picker)
            c_layout.addWidget(alias_btn)

        layout.addWidget(container)
        self.move(pos)

    def _select(self, cat):
        self.result_category = cat
        self.accept()

    def _create_new_category(self):
        name, ok = QInputDialog.getText(
            self,
            "Create Category",
            "Enter new category name:",
            QLineEdit.EchoMode.Normal,
            ""
        )
        if ok and name:
            cat = name.strip()
            if cat:
                if self.tag_library:
                    self.tag_library.add_category(cat)
                self._select(cat)

    def _open_alias_picker(self):
        self.hide()
        dialog = AliasPickerPopup(self.parent(), source_tag=self.tag, tag_library=self.tag_library)
        if dialog.exec() and dialog.result_parent_tag:
            self.result_alias_target = dialog.result_parent_tag
            self.accept()
        else:
            self.reject()


# ── Tag Chip Widget ──────────────────────────────────────────────────────────

class TagInputLineEdit(QLineEdit):
    """Tag input box that cements tags on Tab, Enter, or comma without losing focus."""
    tag_submitted = pyqtSignal(str)

    def event(self, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Tab:
                comp = self.completer()
                if comp and comp.popup().isVisible():
                    cur = comp.currentCompletion()
                    if cur and cur.lower() != self.text().strip().lower():
                        self.setText(cur)
                        comp.popup().hide()
                        return True
                self._submit()
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                comp = self.completer()
                if comp and comp.popup().isVisible():
                    cur = comp.currentCompletion()
                    if cur:
                        self.setText(cur)
                        comp.popup().hide()
                self._submit()
                return True
            if event.text() == ",":
                self._submit()
                return True
        return super().event(event)

    def _submit(self):
        raw = self.text().strip().strip(",").strip()
        if raw:
            self.tag_submitted.emit(raw)
        self.clear()


class TagChip(QFrame):
    """Interactive tag chip supporting skip toggle (left click), approve, alias, and block."""
    toggled = pyqtSignal(str)
    approved = pyqtSignal(str, QPoint)
    aliased = pyqtSignal(str, QPoint)
    blocked = pyqtSignal(str)
    menu_requested = pyqtSignal(str, str, str, QPoint)  # (source_raw, canonical_tag, category_type, pos)

    CHIP_SIZES = {
        "small": {
            "font_size": 10,
            "margins_normal": (6, 2, 6, 2),
            "margins_pending": (6, 2, 3, 2),
            "btn_w": 18,
            "btn_h": 16,
            "btn_font": 9,
        },
        "default": {
            "font_size": 11,
            "margins_normal": (8, 4, 8, 4),
            "margins_pending": (8, 3, 4, 3),
            "btn_w": 20,
            "btn_h": 18,
            "btn_font": 10,
        },
        "large": {
            "font_size": 13,
            "margins_normal": (10, 5, 10, 5),
            "margins_pending": (10, 4, 5, 4),
            "btn_w": 22,
            "btn_h": 20,
            "btn_font": 11,
        },
        "xlarge": {
            "font_size": 15,
            "margins_normal": (12, 6, 12, 6),
            "margins_pending": (12, 5, 6, 5),
            "btn_w": 26,
            "btn_h": 24,
            "btn_font": 12,
        },
    }
    current_size = "default"

    def __init__(self, tag: str, category_type: str, is_skipped: bool = False, display_text: str = None, source_raw_tag: str = None, is_existing_match: bool = False, is_advanced: bool = False, mismatch_reason: str = "", parent=None):
        super().__init__(parent)
        self.tag = tag
        self.source_raw_tag = source_raw_tag or tag
        self.category_type = category_type  # 'approved', 'pending', 'translated', 'existing', 'blocked'
        self.is_skipped = is_skipped
        self.is_existing_match = is_existing_match
        self.is_advanced = is_advanced
        self.mismatch_reason = mismatch_reason
        base_text = display_text or format_tag(tag)
        self.display_text = f"◆ {base_text}" if (is_advanced and not is_skipped) else base_text
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))

        sz = self.CHIP_SIZES.get(TagChip.current_size, self.CHIP_SIZES["default"])
        self.font_size = sz["font_size"]

        layout = QHBoxLayout(self)
        if category_type == "pending" and not is_skipped:
            m = sz["margins_pending"]
            layout.setContentsMargins(m[0], m[1], m[2], m[3])
            layout.setSpacing(4)
        else:
            m = sz["margins_normal"]
            layout.setContentsMargins(m[0], m[1], m[2], m[3])
            layout.setSpacing(4)

        self.label = QLabel(self.display_text)
        self.label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self.label)

        # Style based on category and skip state
        self._apply_style()

        if category_type == "pending" and not is_skipped:
            # Quick approve button
            self.approve_btn = QPushButton("✓")
            self.approve_btn.setFixedSize(sz["btn_w"], sz["btn_h"])
            self.approve_btn.setToolTip("Approve tag into category")
            self.approve_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: #238636;
                    color: #ffffff;
                    border: none;
                    border-radius: 3px;
                    font-size: {sz['btn_font']}px;
                    font-weight: bold;
                    padding: 0;
                }}
                QPushButton:hover {{ background-color: #2ea043; }}
            """)
            self.approve_btn.clicked.connect(self._on_approve_clicked)
            layout.addWidget(self.approve_btn)

            # Quick alias button
            self.alias_btn = QPushButton("↔")
            self.alias_btn.setFixedSize(sz["btn_w"], sz["btn_h"])
            self.alias_btn.setToolTip("Alias this tag to an existing tag (e.g. black belt → belt)")
            self.alias_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: #1f6feb;
                    color: #ffffff;
                    border: none;
                    border-radius: 3px;
                    font-size: {sz['btn_font']}px;
                    font-weight: bold;
                    padding: 0;
                }}
                QPushButton:hover {{ background-color: #388bfd; }}
            """)
            self.alias_btn.clicked.connect(self._on_alias_clicked)
            layout.addWidget(self.alias_btn)

            # Quick block button
            self.block_btn = QPushButton("✕")
            self.block_btn.setFixedSize(sz["btn_w"], sz["btn_h"])
            self.block_btn.setToolTip("Block / Disable this tag")
            self.block_btn.setStyleSheet(f"""
                QPushButton {{
                    background-color: #da3633;
                    color: #ffffff;
                    border: none;
                    border-radius: 3px;
                    font-size: {sz['btn_font']}px;
                    font-weight: bold;
                    padding: 0;
                }}
                QPushButton:hover {{ background-color: #f85149; }}
            """)
            self.block_btn.clicked.connect(lambda: self.blocked.emit(self.tag))
            layout.addWidget(self.block_btn)

    def _apply_style(self):
        fsize = getattr(self, "font_size", 11)
        if self.is_skipped:
            self.setToolTip(f"'{format_tag(self.tag)}' is greyed out (will be removed/skipped when saving).\n• Left-click: restore tag\n• Right-click: options (alias, block, change category, advanced)")
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: #21262d;
                    border: 1px dashed #484f58;
                    border-radius: 5px;
                }}
                QLabel {{
                    background: transparent;
                    color: #6e7681;
                    text-decoration: line-through;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif getattr(self, "mismatch_reason", ""):
            self.setToolTip(
                f"Mismatch: '{format_tag(self.tag)}' — {self.mismatch_reason}.\n"
                f"• Left-click: grey out / remove when saving\n"
                f"• Right-click: options (alias, block, change category)"
            )
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(45, 212, 191, 0.14);
                    border: 1px solid #2dd4bf;
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #5eead4;
                    background-color: rgba(45, 212, 191, 0.24);
                }}
                QLabel {{
                    background: transparent;
                    color: #2dd4bf;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif getattr(self, "is_advanced", False):
            match_note = " (already exists on this image)" if getattr(self, "is_existing_match", False) else ""
            self.setToolTip(f"◆ Advanced tag{match_note}: '{format_tag(self.tag)}'.\n• Left-click: grey out / skip\n• Right-click: options (alias, block, change category, unmark advanced)")
            border_color = "#58a6ff" if getattr(self, "is_existing_match", False) else "#f85149"
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(248, 81, 73, 0.15);
                    border: 1px solid {border_color};
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #ff7b72;
                    background-color: rgba(248, 81, 73, 0.25);
                }}
                QLabel {{
                    background: transparent;
                    color: #f85149;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif self.category_type == "translated":
            match_note = " (already exists on this image)" if getattr(self, "is_existing_match", False) else ""
            self.setToolTip(f"Translated tag{match_note}: '{self.display_text}'.\n• Left-click: grey out / skip\n• Right-click: options (alias, block, change category)")
            border_color = "#58a6ff" if getattr(self, "is_existing_match", False) else "#a371f7"
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(163, 113, 247, 0.15);
                    border: 1px solid {border_color};
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #bc8cff;
                    background-color: rgba(163, 113, 247, 0.25);
                }}
                QLabel {{
                    background: transparent;
                    color: #bc8cff;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif getattr(self, "is_existing_match", False):
            self.setToolTip(f"Existing match: '{format_tag(self.tag)}' already exists on this image.\n• Left-click: grey out / skip (will remove from file when saved)\n• Right-click: options (alias, block, change category)")
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(56, 139, 253, 0.14);
                    border: 1px solid #58a6ff;
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #79c0ff;
                    background-color: rgba(56, 139, 253, 0.24);
                }}
                QLabel {{
                    background: transparent;
                    color: #58a6ff;
                    font-family: Consolas;
                    font-size: {fsize}px;
                    font-weight: 600;
                }}
            """)
        elif self.category_type == "existing":
            self.setToolTip(f"Existing tag on image: '{format_tag(self.tag)}'.\n• Left-click: grey out / remove when saving\n• Right-click: options (alias, block, change category)")
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(56, 139, 253, 0.14);
                    border: 1px solid rgba(88, 166, 255, 0.55);
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #58a6ff;
                    background-color: rgba(56, 139, 253, 0.24);
                }}
                QLabel {{
                    background: transparent;
                    color: #58a6ff;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif self.category_type == "approved":
            self.setToolTip(f"Approved tag: '{format_tag(self.tag)}'.\n• Left-click: grey out / skip\n• Right-click: options (alias, block, change category)")
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(46, 160, 67, 0.16);
                    border: 1px solid #2ea043;
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #3fb950;
                    background-color: rgba(46, 160, 67, 0.26);
                }}
                QLabel {{
                    background: transparent;
                    color: #3fb950;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)
        elif self.category_type == "pending":
            self.setToolTip(f"Pending tag: '{format_tag(self.tag)}'.\n• Left-click: grey out / skip\n• Right-click: options (alias, block, change category)\n• Quick actions: ✓ approve, ↔ alias, ✕ block")
            self.setStyleSheet(f"""
                TagChip {{
                    background-color: rgba(210, 153, 34, 0.15);
                    border: 1px solid #d29922;
                    border-radius: 5px;
                }}
                TagChip:hover {{
                    border-color: #f0883e;
                    background-color: rgba(210, 153, 34, 0.25);
                }}
                QLabel {{
                    background: transparent;
                    color: #f0883e;
                    font-family: Consolas;
                    font-size: {fsize}px;
                }}
            """)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.toggled.emit(self.tag)
        elif event.button() == Qt.MouseButton.RightButton:
            pos = self.mapToGlobal(event.pos())
            target_source = self.source_raw_tag if self.source_raw_tag else self.tag
            self.menu_requested.emit(target_source, self.tag, self.category_type, pos)
        super().mousePressEvent(event)

    def _on_approve_clicked(self):
        pos = self.approve_btn.mapToGlobal(QPoint(0, self.approve_btn.height()))
        self.approved.emit(self.tag, pos)

    def _on_alias_clicked(self):
        pos = self.alias_btn.mapToGlobal(QPoint(0, self.alias_btn.height()))
        target_source = self.source_raw_tag if self.source_raw_tag else self.tag
        self.aliased.emit(target_source, pos)


# ── Flow Layout for Tag Chips ────────────────────────────────────────────────

class FlowLayout(QLayout):
    """
    Standard wrapping flow layout for PyQt6.
    Inherits from QLayout to properly calculate dynamic geometry and height-for-width.
    """

    def __init__(self, parent=None, margin=0, spacing=4):
        super().__init__(parent)
        self.setContentsMargins(margin, margin, margin, margin)
        self._spacing = spacing
        self.item_list = []

    def __del__(self):
        item = self.takeAt(0)
        while item:
            item = self.takeAt(0)

    def addItem(self, item):
        self.item_list.append(item)

    def count(self):
        return len(self.item_list)

    def itemAt(self, index):
        if 0 <= index < len(self.item_list):
            return self.item_list[index]
        return None

    def takeAt(self, index):
        if 0 <= index < len(self.item_list):
            return self.item_list.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._do_layout(QRect(0, 0, width, 0), apply_geom=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do_layout(rect, apply_geom=True)

    def sizeHint(self):
        parent = self.parentWidget()
        if parent and parent.width() > 0:
            return QSize(parent.width(), self.heightForWidth(parent.width()))
        return self.minimumSize()

    def minimumSize(self):
        return QSize(0, 0)

    def spacing(self):
        return self._spacing

    def setSpacing(self, spacing):
        self._spacing = spacing

    def _do_layout(self, rect, apply_geom=True):
        margins = self.contentsMargins()
        effective_rect = rect.adjusted(+margins.left(), +margins.top(), -margins.right(), -margins.bottom())
        x = effective_rect.x()
        y = effective_rect.y()
        line_height = 0
        spacing = self._spacing

        for item in self.item_list:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue

            item_size = item.sizeHint()
            next_x = x + item_size.width() + spacing

            if next_x - spacing > effective_rect.right() and line_height > 0:
                x = effective_rect.x()
                y = y + line_height + spacing
                next_x = x + item_size.width() + spacing
                line_height = 0

            if apply_geom:
                item.setGeometry(QRect(QPoint(x, y), item_size))

            x = next_x
            line_height = max(line_height, item_size.height())

        return y + line_height - rect.y() + margins.bottom()


class FlowContainer(QWidget):
    """
    Wrapping container widget for FlowLayout that properly advertises and reports
    height-for-width to parent layouts (such as QVBoxLayout inside a QScrollArea),
    preventing row overlaps when chips wrap.
    """
    def __init__(self, parent=None, margin=2, spacing=5):
        super().__init__(parent)
        self.flow = FlowLayout(self, margin=margin, spacing=spacing)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self.flow.heightForWidth(width)

    def sizeHint(self):
        w = self.width()
        if w > 0:
            return QSize(w, self.flow.heightForWidth(w))
        return self.flow.sizeHint()

    def minimumSizeHint(self):
        return QSize(0, 0)

    def addWidget(self, widget):
        self.flow.addWidget(widget)


# ── Removable Alias Chip ─────────────────────────────────────────────────────

class RemovableAliasChip(QFrame):
    """Small chip showing an alias with a remove button and right-click context menu."""
    removed = pyqtSignal(str)
    make_tag_requested = pyqtSignal(str, QPoint)

    def __init__(self, alias: str, parent=None):
        super().__init__(parent)
        self.alias = alias
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip(f"Alias: '{format_tag(alias)}'\n• Right-click: Convert back to standalone tag or remove")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 2, 4, 2)
        layout.setSpacing(4)
        self.setStyleSheet("""
            RemovableAliasChip {
                background-color: rgba(31, 111, 235, 0.13);
                border: 1px solid #388bfd;
                border-radius: 4px;
            }
        """)

        lbl = QLabel(format_tag(alias))
        lbl.setStyleSheet("color: #58a6ff; font-family: Consolas; font-size: 11px;")
        layout.addWidget(lbl)

        del_btn = QPushButton("✕")
        del_btn.setFixedSize(14, 14)
        del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        del_btn.setToolTip(f"Remove alias '{format_tag(alias)}'")
        del_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #8b949e;
                border: none;
                font-size: 9px;
                font-weight: bold;
                padding: 0;
            }
            QPushButton:hover {
                color: #f85149;
            }
        """)
        del_btn.clicked.connect(lambda: self.removed.emit(self.alias))
        layout.addWidget(del_btn)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #161b22;
                border: 1px solid #30363d;
                color: #e6edf3;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 18px;
                border-radius: 4px;
                font-size: 11px;
            }
            QMenu::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)
        make_tag_act = menu.addAction("🏷️ Make Tag (convert to standalone tag)")
        remove_act = menu.addAction("✕ Remove Alias")
        action = menu.exec(event.globalPos())
        if action == make_tag_act:
            self.make_tag_requested.emit(self.alias, event.globalPos())
        elif action == remove_act:
            self.removed.emit(self.alias)


# ── Add New Tag Dialog ───────────────────────────────────────────────────────

class AddTagDialog(QDialog):
    """Modal dialog to add a new tag to the library with category selection and optional initial aliases."""

    def __init__(self, parent, tag_library: TagLibrary, default_category: str = None, prefill_tag: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Add New Tag to Library")
        self.setFixedSize(460, 360)
        self.tag_library = tag_library
        self.created_tag = None
        self.target_category = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)

        header = QLabel("<b>Add New Approved Tag</b>")
        header.setStyleSheet("color: #58a6ff; font-size: 15px;")
        layout.addWidget(header)

        # 1. Tag name input
        tag_vbox = QVBoxLayout()
        tag_vbox.setSpacing(4)
        tag_lbl = QLabel("Tag Name:")
        tag_lbl.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 11px;")
        tag_vbox.addWidget(tag_lbl)

        self.tag_input = QLineEdit()
        self.tag_input.setPlaceholderText("e.g. leather jacket, sunglasses, sunset...")
        self.tag_input.setText(prefill_tag)
        self.tag_input.setStyleSheet("""
            QLineEdit {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 7px 10px;
                color: #e6edf3;
                font-size: 13px;
            }
            QLineEdit:focus { border-color: #58a6ff; }
        """)
        tag_vbox.addWidget(self.tag_input)
        layout.addLayout(tag_vbox)

        # 2. Category selection
        cat_vbox = QVBoxLayout()
        cat_vbox.setSpacing(4)
        cat_lbl = QLabel("Category:")
        cat_lbl.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 11px;")
        cat_vbox.addWidget(cat_lbl)

        self.category_combo = QComboBox()
        self.category_combo.setEditable(False)
        self.category_combo.setStyleSheet("""
            QComboBox {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 6px 12px;
                color: #e6edf3;
                font-size: 13px;
            }
            QComboBox:hover { border-color: #58a6ff; }
            QComboBox:focus { border-color: #58a6ff; }
            QComboBox::drop-down {
                subcontrol-origin: padding;
                subcontrol-position: top right;
                width: 28px;
                border-left: 1px solid #30363d;
                border-top-right-radius: 6px;
                border-bottom-right-radius: 6px;
            }
            QComboBox::down-arrow {
                border-left: 4px solid transparent;
                border-right: 4px solid transparent;
                border-top: 5px solid #8b949e;
                width: 0;
                height: 0;
            }
            QComboBox::down-arrow:hover {
                border-top-color: #58a6ff;
            }
            QComboBox QAbstractItemView {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px;
                color: #e6edf3;
                selection-background-color: #1f6feb;
                selection-color: #ffffff;
            }
        """)
        existing_cats = sorted(self.tag_library.approved.keys()) or ["General"]
        for c in existing_cats:
            self.category_combo.addItem(c)
        self.category_combo.addItem("➕ + Add New Category...")

        if default_category and default_category in existing_cats:
            self.category_combo.setCurrentText(default_category)

        self.category_combo.currentIndexChanged.connect(self._on_category_changed)

        cat_vbox.addWidget(self.category_combo)
        layout.addLayout(cat_vbox)

        # 3. Optional initial aliases
        alias_vbox = QVBoxLayout()
        alias_vbox.setSpacing(4)
        alias_lbl = QLabel("Aliases (optional, comma-separated):")
        alias_lbl.setStyleSheet("color: #8b949e; font-weight: 600; font-size: 11px;")
        alias_vbox.addWidget(alias_lbl)

        self.alias_input = QLineEdit()
        self.alias_input.setPlaceholderText("e.g. biker jacket, motorcycle jacket")
        self.alias_input.setStyleSheet("""
            QLineEdit {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 7px 10px;
                color: #e6edf3;
                font-size: 13px;
            }
            QLineEdit:focus { border-color: #58a6ff; }
        """)
        alias_vbox.addWidget(self.alias_input)
        layout.addLayout(alias_vbox)

        # Feedback / error message
        self.feedback_lbl = QLabel("")
        self.feedback_lbl.setStyleSheet("color: #f85149; font-size: 11px;")
        layout.addWidget(self.feedback_lbl)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        self.save_btn = QPushButton("✓ Add Tag")
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 7px 20px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
        """)
        self.save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(self.save_btn)

        layout.addLayout(btn_layout)

        # Keyboard shortcuts
        self.tag_input.returnPressed.connect(self._on_save)
        self.alias_input.returnPressed.connect(self._on_save)

    def _on_category_changed(self, index):
        if self.category_combo.itemText(index) == "➕ + Add New Category...":
            from PyQt6.QtWidgets import QInputDialog
            new_cat, ok = QInputDialog.getText(
                self, "New Category", "Enter new category name:",
                QLineEdit.EchoMode.Normal, ""
            )
            clean_cat = new_cat.strip() if new_cat else ""
            if ok and clean_cat:
                self.tag_library.add_category(clean_cat)
                insert_idx = self.category_combo.count() - 1
                self.category_combo.insertItem(insert_idx, clean_cat)
                self.category_combo.setCurrentIndex(insert_idx)
            else:
                self.category_combo.setCurrentIndex(0)

    def _on_test_prompts(self):
        cur_opts = [
            {"tag": te.text().strip(), "prompt": pe.text().strip()}
            for te, pe in self.option_rows
            if te.text().strip() or pe.text().strip()
        ]
        cur_gate = {
            "yes_prompt": self.gate_yes_input.text().strip(),
            "no_prompt": self.gate_no_input.text().strip(),
        }
        dlg = ClipPromptTesterDialog(self, options=cur_opts, gate_check=cur_gate, apply_mode=True)
        if dlg.exec() and dlg.applied_options:
            for i in reversed(range(self.options_layout.count())):
                item = self.options_layout.takeAt(i)
                if item.layout():
                    while item.layout().count():
                        w = item.layout().takeAt(0).widget()
                        if w:
                            w.deleteLater()
            self.option_rows.clear()
            for opt in dlg.applied_options:
                self._add_option_row("Tag name (blank = no tag)", "CLIP prompt description...", opt.get("tag", ""), opt.get("prompt", ""))
            if dlg.applied_gate:
                self.gate_yes_input.setText(dlg.applied_gate.get("yes_prompt", ""))
                self.gate_no_input.setText(dlg.applied_gate.get("no_prompt", ""))

    def _on_save(self):
        raw_tag = self.tag_input.text().strip()
        if not raw_tag:
            self.feedback_lbl.setText("Please enter a tag name.")
            self.tag_input.setFocus()
            return

        cat = self.category_combo.currentText().strip()
        if not cat or cat == "➕ + Add New Category...":
            cat = "General"

        norm_tag = self.tag_library.normalize(raw_tag)

        # Check if already approved
        for existing_cat, tags in self.tag_library.approved.items():
            if norm_tag in [self.tag_library.normalize(t) for t in tags]:
                self.feedback_lbl.setText(f"Tag already exists in '{existing_cat}'.")
                return

        # Add tag to library
        self.tag_library.approve_tag(norm_tag, cat)
        self.created_tag = norm_tag
        self.target_category = cat

        # Add any initial aliases
        raw_aliases = self.alias_input.text().strip()
        if raw_aliases:
            for part in raw_aliases.split(","):
                alias_clean = part.strip()
                if alias_clean:
                    self.tag_library.add_alias(norm_tag, alias_clean)

        self.accept()


# ── Tag Library Manager (Tabs: Approved + Aliases & Blocked Tags) ────────────

class LibraryManagerWidget(QWidget):
    """
    Two-tab tag library manager:
      Tab 1: 5-Column Approved Categories with live search and dynamic Alias Management
      Tab 2: Blocked / Disabled Tags with unblock and category restore tools
    """
    library_updated = pyqtSignal()

    def __init__(self, tag_library: TagLibrary, parent=None):
        super().__init__(parent)
        self.library = tag_library
        self.selected_tag = None
        self.selected_category = None
        self.show_advanced = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Tab Widget
        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget)

        # TAB 1: Approved Tags & Aliases
        self.tab_approved = QWidget()
        self._init_approved_tab()
        self.tab_widget.addTab(self.tab_approved, "✓ Approved Tags & Aliases")

        # TAB 2: Blocked / Disabled Tags
        self.tab_blocked = QWidget()
        self._init_blocked_tab()
        self.tab_widget.addTab(self.tab_blocked, "✕ Blocked / Disabled Tags")

        # TAB 3: Tag Rules (Implications & Multi-Tag Combos)
        self.tab_rules = QWidget()
        self._init_rules_tab()
        self.tab_widget.addTab(self.tab_rules, "🔗 Tag Rules")

        # TAB 4: Custom Attributes (CLIP)
        self.tab_attributes = QWidget()
        self._init_attributes_tab()
        self.tab_widget.addTab(self.tab_attributes, "🎯 Custom Attributes (CLIP)")

        self.tab_widget.currentChanged.connect(self._on_tab_changed)

        # Initial data load
        self.refresh()

    def refresh(self):
        """Refresh all tabs."""
        self._refresh_columns()
        self._refresh_blocked_list()

    def focus_tag(self, tag_name: str):
        """Switch to Approved Tags & Aliases tab and filter by tag_name."""
        self.tab_widget.setCurrentIndex(0)
        self.search_input.setText(format_tag(tag_name))
        self.search_input.setFocus()
        self._refresh_rules_list()
        self._refresh_attributes_list()

    def _on_tab_changed(self, index: int):
        if index == 0:
            self._refresh_columns()
        elif index == 1:
            self._refresh_blocked_list()
        elif index == 2:
            self._refresh_rules_list()
        else:
            self._refresh_attributes_list()

    # ── TAB 1: Approved & Aliases Setup ──────────────────────────────────────

    def _init_approved_tab(self):
        tab_layout = QVBoxLayout(self.tab_approved)
        tab_layout.setContentsMargins(8, 8, 8, 8)
        tab_layout.setSpacing(10)

        # Top Bar: Search, Stats, Actions
        top_bar = QHBoxLayout()

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("🔍 Search approved tags...")
        self.search_input.setMinimumWidth(240)
        self.search_input.setClearButtonEnabled(True)
        self.search_input.textChanged.connect(self._refresh_columns)
        top_bar.addWidget(self.search_input)

        self.clear_search_btn = QPushButton("✕ Clear")
        self.clear_search_btn.setToolTip("Clear search query")
        self.clear_search_btn.setFixedHeight(30)
        self.clear_search_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #30363d;
                color: #e6edf3;
            }
        """)
        self.clear_search_btn.clicked.connect(self._clear_search)
        top_bar.addWidget(self.clear_search_btn)

        self.reload_lib_btn = QPushButton("🔄 Reload")
        self.reload_lib_btn.setToolTip("Reload tag libraries, rules, and custom attributes from disk")
        self.reload_lib_btn.setFixedHeight(30)
        self.reload_lib_btn.clicked.connect(self._on_reload_library)
        top_bar.addWidget(self.reload_lib_btn)

        self.selected_label = QLabel("No tag selected")
        self.selected_label.setStyleSheet("color: #8b949e; font-style: italic;")
        top_bar.addWidget(self.selected_label)

        top_bar.addStretch()

        self.add_category_btn = QPushButton("📁 + Add Category")
        self.add_category_btn.setToolTip("Create a new category in the approved library")
        self.add_category_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(31, 111, 235, 0.13);
                color: #58a6ff;
                border: 1px solid #388bfd;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)
        self.add_category_btn.clicked.connect(self._on_add_category)
        top_bar.addWidget(self.add_category_btn)

        self.add_tag_btn = QPushButton("+ Add New Tag")
        self.add_tag_btn.setToolTip("Add a new tag to the library")
        self.add_tag_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                border: 1px solid #2ea043;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #2ea043;
            }
        """)
        self.add_tag_btn.clicked.connect(lambda: self._open_add_tag_dialog())
        top_bar.addWidget(self.add_tag_btn)

        self.move_btn = QPushButton("⇄ Move Category")
        self.move_btn.setEnabled(False)
        self.move_btn.clicked.connect(self._on_move_tag)
        top_bar.addWidget(self.move_btn)

        self.adv_btn = QPushButton("◆ Advanced")
        self.adv_btn.setEnabled(False)
        self.adv_btn.setStyleSheet("QPushButton { color: #f85149; border-color: rgba(248, 81, 73, 0.33); } QPushButton:hover { border-color: #f85149; background-color: rgba(218, 54, 51, 0.13); }")
        self.adv_btn.setToolTip("Mark or unmark the selected tag as an Advanced Tag")
        self.adv_btn.clicked.connect(self._on_toggle_advanced_tag)
        top_bar.addWidget(self.adv_btn)

        self.block_btn = QPushButton("✕ Block Tag")
        self.block_btn.setEnabled(False)
        self.block_btn.clicked.connect(self._on_block_tag)
        top_bar.addWidget(self.block_btn)

        self.remove_btn = QPushButton("🗑 Remove")
        self.remove_btn.setEnabled(False)
        self.remove_btn.clicked.connect(self._on_remove_tag)
        top_bar.addWidget(self.remove_btn)

        tab_layout.addLayout(top_bar)

        # 5 Columns Area in ScrollArea
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.columns_container = QWidget()
        self.columns_layout = QHBoxLayout(self.columns_container)
        self.columns_layout.setContentsMargins(0, 0, 0, 0)
        self.columns_layout.setSpacing(10)

        scroll_area.setWidget(self.columns_container)
        tab_layout.addWidget(scroll_area, stretch=1)

        # Bottom Card: Alias Management Panel
        self.alias_panel = QFrame()
        self.alias_panel.setObjectName("aliasPanel")
        self.alias_panel.setStyleSheet("""
            #aliasPanel {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
            }
        """)
        alias_vlayout = QVBoxLayout(self.alias_panel)
        alias_vlayout.setContentsMargins(12, 10, 12, 10)
        alias_vlayout.setSpacing(8)

        self.alias_header = QLabel("Aliases: Select any tag in the columns above to view and manage its aliases")
        self.alias_header.setStyleSheet("color: #8b949e; font-style: italic; font-size: 12px;")
        alias_vlayout.addWidget(self.alias_header)

        # Container for alias chips
        self.aliases_container = QWidget()
        self.aliases_flow = FlowLayout(self.aliases_container, margin=0, spacing=6)
        alias_vlayout.addWidget(self.aliases_container)

        # Controls row for adding / linking aliases
        alias_ctrl_layout = QHBoxLayout()
        alias_ctrl_layout.setSpacing(8)

        self.new_alias_input = QLineEdit()
        self.new_alias_input.setPlaceholderText("Type new alias string to map to this tag (e.g. waist belt)...")
        self.new_alias_input.setEnabled(False)
        self.new_alias_input.returnPressed.connect(self._on_add_alias)
        self.new_alias_input.textChanged.connect(self._update_add_alias_button_text)
        alias_ctrl_layout.addWidget(self.new_alias_input, 1)

        self.add_alias_btn = QPushButton("+ Add Alias")
        self.add_alias_btn.setEnabled(False)
        self.add_alias_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(35, 134, 54, 0.13);
                color: #3fb950;
                border: 1px solid #2ea043;
                border-radius: 6px;
                font-weight: 600;
                padding: 6px 14px;
            }
            QPushButton:hover {
                background-color: #238636;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #21262d;
                border-color: #30363d;
                color: #484f58;
            }
        """)
        self.add_alias_btn.clicked.connect(self._on_add_alias)
        alias_ctrl_layout.addWidget(self.add_alias_btn)

        self.link_existing_btn = QPushButton("Select tag to use as Alias...")
        self.link_existing_btn.setEnabled(False)
        self.link_existing_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(31, 111, 235, 0.13);
                color: #58a6ff;
                border: 1px solid #388bfd;
                border-radius: 6px;
                font-weight: 600;
                padding: 6px 14px;
            }
            QPushButton:hover {
                background-color: #1f6feb;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #21262d;
                border-color: #30363d;
                color: #484f58;
            }
        """)
        self.link_existing_btn.clicked.connect(self._on_link_existing_tag)
        alias_ctrl_layout.addWidget(self.link_existing_btn)

        self.use_as_alias_btn = QPushButton("Use tag as alias under existing tag...")
        self.use_as_alias_btn.setEnabled(False)
        self.use_as_alias_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(137, 87, 229, 0.13);
                color: #d2a8ff;
                border: 1px solid #8957e5;
                border-radius: 6px;
                font-weight: 600;
                padding: 6px 14px;
            }
            QPushButton:hover {
                background-color: #8957e5;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #21262d;
                border-color: #30363d;
                color: #484f58;
            }
        """)
        self.use_as_alias_btn.clicked.connect(self._on_use_as_alias)
        alias_ctrl_layout.addWidget(self.use_as_alias_btn)

        alias_vlayout.addLayout(alias_ctrl_layout)
        tab_layout.addWidget(self.alias_panel)

    def _on_reload_library(self):
        self.library._approved_index = None
        self.library._alias_index = None
        self.library._load_all()
        self.refresh()
        self.library_updated.emit()

    def _refresh_columns(self):
        # Clear existing column widgets
        while self.columns_layout.count():
            item = self.columns_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        categories = sorted(self.library.approved.keys())
        search_query = self.search_input.text().strip().lower().replace("_", " ")

        for category in categories:
            col_frame = QFrame()
            col_frame.setObjectName("colFrame")
            col_frame.setMinimumWidth(220)
            col_frame.setStyleSheet("""
                #colFrame {
                    background-color: #161b22;
                    border: 1px solid #30363d;
                    border-radius: 8px;
                }
            """)
            col_frame.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            col_frame.customContextMenuRequested.connect(lambda pos, c=category: self._show_category_menu(c, QCursor.pos()))

            col_layout = QVBoxLayout(col_frame)
            col_layout.setContentsMargins(8, 8, 8, 8)
            col_layout.setSpacing(6)

            # Header
            tags_dict = self.library.approved[category]
            matching_tags = [
                t for t in sorted(tags_dict.keys())
                if (self.show_advanced or not self.library.is_advanced(t))
                and (not search_query or search_query in t.lower().replace("_", " "))
            ]

            header_layout = QHBoxLayout()
            header_layout.setSpacing(4)

            cat_label = QLabel(f"<b>{category}</b> ({len(matching_tags)})")
            cat_label.setStyleSheet("color: #58a6ff; font-size: 13px; background: transparent;")
            cat_label.setToolTip(f"Category: {category}\nRight-click for options")
            header_layout.addWidget(cat_label)

            header_layout.addStretch()

            add_btn = QPushButton("+")
            add_btn.setFixedSize(24, 24)
            add_btn.setToolTip(f"Add tag to {category}")
            add_btn.setStyleSheet("""
                QPushButton {
                    background-color: #21262d;
                    color: #58a6ff;
                    border: 1px solid #30363d;
                    border-radius: 4px;
                    font-weight: bold;
                    font-size: 14px;
                    padding: 0;
                }
                QPushButton:hover {
                    background-color: rgba(31, 111, 235, 0.2);
                    border-color: #58a6ff;
                }
            """)
            add_btn.clicked.connect(lambda _, c=category: self._add_tag_to_category(c))
            header_layout.addWidget(add_btn)

            del_btn = QPushButton("✕")
            del_btn.setFixedSize(24, 24)
            del_btn.setToolTip(f"Delete category '{category}'")
            del_btn.setStyleSheet("""
                QPushButton {
                    background-color: #21262d;
                    color: #8b949e;
                    border: 1px solid #30363d;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 0;
                }
                QPushButton:hover {
                    background-color: rgba(218, 54, 51, 0.2);
                    color: #f85149;
                    border-color: #da3633;
                }
            """)
            del_btn.clicked.connect(lambda _, c=category: self._remove_category(c))
            header_layout.addWidget(del_btn)

            col_layout.addLayout(header_layout)

            # Tag list for this category
            tag_list = QListWidget()
            tag_list.setStyleSheet("""
                QListWidget::item {
                    padding: 5px 8px;
                    border-radius: 4px;
                    background-color: #21262d;
                    color: #e6edf3;
                    margin: 1px 0px;
                }
                QListWidget::item:hover {
                    background-color: #30363d;
                }
                QListWidget::item:selected {
                    background-color: #1f6feb;
                    color: #ffffff;
                }
            """)

            for t in matching_tags:
                aliases = tags_dict.get(t, [])
                is_adv = self.library.is_advanced(t)
                prefix = "◆ " if is_adv else ""
                display = f"{prefix}{format_tag(t)}" if not aliases else f"{prefix}{format_tag(t)}  ({len(aliases)} aliases)"
                item = QListWidgetItem(display)
                if is_adv:
                    item.setForeground(QBrush(QColor("#f85149")))
                item.setData(Qt.ItemDataRole.UserRole, (t, category))
                tag_list.addItem(item)
                if self.selected_tag == t and self.selected_category == category:
                    tag_list.setCurrentItem(item)

            tag_list.itemClicked.connect(self._on_tag_item_clicked)
            tag_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tag_list.customContextMenuRequested.connect(
                lambda pos, tl=tag_list: self._show_library_tag_menu(tl, pos)
            )
            col_layout.addWidget(tag_list)

            self.columns_layout.addWidget(col_frame)

        self._refresh_alias_panel()

    def _show_library_tag_menu(self, tag_list: QListWidget, pos: QPoint):
        """Show context menu when right-clicking a tag in the library columns."""
        item = tag_list.itemAt(pos)
        if not item:
            return
        tag_list.setCurrentItem(item)
        self._on_tag_item_clicked(item)
        if not self.selected_tag:
            return

        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #161b22;
                border: 1px solid #30363d;
                color: #e6edf3;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 18px;
                border-radius: 4px;
                font-size: 11px;
            }
            QMenu::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)

        make_alias_act = menu.addAction("🔗 Make Alias of Another Tag")
        add_alias_act = menu.addAction("➕ Add Alias to This Tag")
        add_rule_act = menu.addAction("⚡ Add Tag Rule (When This Tag...)")
        move_act = menu.addAction("⇄ Move Category")
        is_adv = self.library.is_advanced(self.selected_tag)
        adv_act = menu.addAction("◇ Unmark Advanced" if is_adv else "◆ Mark as Advanced")
        menu.addSeparator()
        block_act = menu.addAction("🚫 Block Tag")
        remove_act = menu.addAction("🗑 Remove Tag")

        action = menu.exec(tag_list.mapToGlobal(pos))
        if not action:
            return

        if action == make_alias_act:
            self._on_make_alias_tag()
        elif action == add_alias_act:
            self._on_add_alias()
        elif action == add_rule_act:
            self._on_add_rule_from_tag()
        elif action == move_act:
            self._on_move_tag()
        elif action == adv_act:
            self._on_toggle_advanced_tag()
        elif action == block_act:
            self._on_block_tag()
        elif action == remove_act:
            self._on_remove_tag()

    def _on_add_rule_from_tag(self):
        """Open TagRuleDialog pre-populated with the currently selected library tag."""
        if not self.selected_tag:
            return
        dlg = TagRuleDialog(self, self.library, initial_when_tag=self.selected_tag)
        if dlg.exec() and dlg.result_when and dlg.result_add:
            self.library.add_rule(dlg.result_when, dlg.result_add, advanced=dlg.result_advanced)
            self._refresh_rules_list()
            self._refresh_columns()
            self.library_updated.emit()

    def _on_make_alias_tag(self):
        """Convert the selected approved tag into an alias of another approved tag."""
        if not self.selected_tag:
            return
        dialog = AliasPickerPopup(
            self,
            source_tag=self.selected_tag,
            tag_library=self.library,
            title=f"Make '{format_tag(self.selected_tag)}' an Alias",
            prompt=f"Choose the parent tag that <b>'{format_tag(self.selected_tag)}'</b> should become an alias of:"
        )
        if dialog.exec() and dialog.result_parent_tag:
            target = dialog.result_parent_tag
            if self.library.normalize(target) == self.library.normalize(self.selected_tag):
                return
            old_tag = self.selected_tag
            if dialog.keep_original:
                self.library.add_rule([old_tag], [target])
                self._refresh_rules_list()
                self.library_updated.emit()
                return
            # Preserve any existing aliases on the tag being converted
            existing_aliases = list(self.library.approved.get(self.selected_category, {}).get(self.selected_tag, []))
            self.library.remove_approved(old_tag)
            self.library.add_alias(target, old_tag)
            for al in existing_aliases:
                self.library.add_alias(target, al)
            self.selected_tag = None
            self.selected_category = None
            self._refresh_columns()
            self.library_updated.emit()

    def set_advanced_visible(self, enabled: bool):
        self.show_advanced = enabled
        self._refresh_columns()
        self._refresh_rules_list()
        self._refresh_attributes_list()

    def _on_toggle_advanced_tag(self):
        if not self.selected_tag:
            return
        new_state = self.library.toggle_advanced(self.selected_tag)
        self.adv_btn.setText("◇ Unmark Advanced" if new_state else "◆ Mark Advanced")
        self._refresh_columns()
        self.library_updated.emit()

    def _on_tag_item_clicked(self, item):
        data = item.data(Qt.ItemDataRole.UserRole)
        if data:
            self.selected_tag, self.selected_category = data
            is_adv = self.library.is_advanced(self.selected_tag)
            adv_badge = " <span style='color:#f85149;'>[◆ Advanced]</span>" if is_adv else ""
            self.selected_label.setText(f"Selected: <b>{format_tag(self.selected_tag)}</b> ({self.selected_category}){adv_badge}")
            self.move_btn.setEnabled(True)
            self.adv_btn.setEnabled(True)
            self.adv_btn.setText("◇ Unmark Advanced" if is_adv else "◆ Mark Advanced")
            self.block_btn.setEnabled(True)
            self.remove_btn.setEnabled(True)
            self._refresh_alias_panel()

    def _refresh_alias_panel(self):
        """Update the alias list and controls for currently selected tag."""
        # Clear existing chips in flow layout
        while self.aliases_flow.count():
            item = self.aliases_flow.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        if not self.selected_tag or self.selected_category not in self.library.approved:
            self.alias_header.setText("Aliases: Select any tag in the columns above to view and manage its aliases")
            self.alias_header.setStyleSheet("color: #8b949e; font-style: italic; font-size: 12px; background: transparent;")
            self.new_alias_input.setEnabled(False)
            self._update_add_alias_button_text()
            self.link_existing_btn.setEnabled(False)
            self.link_existing_btn.setText("Select tag to use as Alias...")
            self.link_existing_btn.setToolTip("")
            self.use_as_alias_btn.setEnabled(False)
            self.use_as_alias_btn.setText("Use tag as alias under existing tag...")
            self.use_as_alias_btn.setToolTip("")
            return

        formatted = format_tag(self.selected_tag)
        self.alias_header.setText(f"Aliases for: <b>{formatted}</b> ({self.selected_category})")
        self.alias_header.setStyleSheet("color: #58a6ff; font-weight: bold; font-size: 12px; background: transparent;")
        self.new_alias_input.setEnabled(True)
        self._update_add_alias_button_text()
        self.link_existing_btn.setEnabled(True)
        self.link_existing_btn.setText(f'Select tag to use as Alias under "{formatted}"')
        self.link_existing_btn.setToolTip(f'Convert an existing tag into an alias under "{formatted}"')
        self.use_as_alias_btn.setEnabled(True)
        self.use_as_alias_btn.setText(f'Use "{formatted}" as alias under existing tag')
        self.use_as_alias_btn.setToolTip(f'Convert "{formatted}" into an alias under another approved tag')

        aliases = self.library.get_aliases(self.selected_tag)
        if not aliases:
            empty_lbl = QLabel("(No aliases defined for this tag. Add or link one below)")
            empty_lbl.setStyleSheet("color: #6e7681; font-style: italic; font-size: 11px; background: transparent;")
            self.aliases_flow.addWidget(empty_lbl)
        else:
            for alias in aliases:
                chip = RemovableAliasChip(alias)
                chip.removed.connect(self._on_remove_alias)
                chip.make_tag_requested.connect(self._on_convert_alias_to_tag)
                self.aliases_flow.addWidget(chip)

    def _on_convert_alias_to_tag(self, alias: str, global_pos: QPoint):
        """Convert an alias back into a standalone approved tag in a chosen category."""
        if not self.selected_tag:
            return
        cats = sorted(self.library.approved.keys()) or ["General"]
        # Put current parent tag's category first for convenience
        if self.selected_category in cats:
            cats = [self.selected_category] + [c for c in cats if c != self.selected_category]

        popup = CategoryPickerPopup(
            self,
            alias,
            cats,
            global_pos,
            tag_library=self.library,
            title=f"Convert Alias '{format_tag(alias)}' to Tag"
        )
        if popup.exec() and popup.result_category:
            chosen_cat = popup.result_category
            self.library.remove_alias(self.selected_tag, alias)
            self.library.approve_tag(alias, chosen_cat)
            self._refresh_columns()
            self.library_updated.emit()

    def _update_add_alias_button_text(self):
        """Dynamically update add alias button label based on selected tag and input text."""
        if not self.selected_tag or self.selected_category not in self.library.approved:
            self.add_alias_btn.setEnabled(False)
            self.add_alias_btn.setText("+ Add Alias")
            self.add_alias_btn.setToolTip("")
            return

        self.add_alias_btn.setEnabled(True)
        tag_disp = format_tag(self.selected_tag)
        typed = self.new_alias_input.text().strip()
        if typed:
            self.add_alias_btn.setText(f'Add "{typed}" as an alias under "{tag_disp}"')
            self.add_alias_btn.setToolTip(f'Register "{typed}" as an alias of "{tag_disp}"')
        else:
            self.add_alias_btn.setText(f'+ Add Alias under "{tag_disp}"')
            self.add_alias_btn.setToolTip(f'Type an alias name and click to add under "{tag_disp}"')

    def _on_add_alias(self):
        if not self.selected_tag:
            return
        text = self.new_alias_input.text().strip()
        if not text:
            return
        self.library.add_alias(self.selected_tag, text)
        self.new_alias_input.clear()
        self._refresh_alias_panel()
        self._refresh_columns()
        self.library_updated.emit()

    def _on_remove_alias(self, alias: str):
        if not self.selected_tag:
            return
        self.library.remove_alias(self.selected_tag, alias)
        self._refresh_alias_panel()
        self._refresh_columns()
        self.library_updated.emit()

    def _on_link_existing_tag(self):
        if not self.selected_tag:
            return
        current_tag = self.selected_tag
        formatted = format_tag(current_tag)
        prompt_text = (
            f"Select an existing approved tag to convert into an alias under <b>{formatted}</b>:<br>"
            f"<span style='color: #8b949e; font-size: 11px;'>The selected tag will be converted to an alias and removed from its current category.</span>"
        )
        dialog = AliasPickerPopup(
            self,
            source_tag=current_tag,
            tag_library=self.library,
            title=f"Select tag to use as Alias under '{formatted}'",
            prompt=prompt_text,
            exclude_tags=[current_tag],
            allow_create_new=False
        )
        if dialog.exec() and dialog.result_parent_tag:
            chosen_tag = dialog.result_parent_tag
            self.library.add_alias(current_tag, chosen_tag)
            self._refresh_alias_panel()
            self._refresh_columns()
            self.library_updated.emit()
            QMessageBox.information(
                self,
                "Alias Linked",
                f"'{format_tag(chosen_tag)}' is now registered as an alias under '{formatted}'!"
            )

    def _on_use_as_alias(self):
        if not self.selected_tag:
            return
        current_tag = self.selected_tag
        current_cat = self.selected_category
        formatted = format_tag(current_tag)
        prompt_text = (
            f"Select an existing approved tag that <b>{formatted}</b> will become an alias under:<br>"
            f"<span style='color: #8b949e; font-size: 11px;'>'{formatted}' will be removed from '{current_cat}' and become an alias under the chosen tag.</span>"
        )
        dialog = AliasPickerPopup(
            self,
            source_tag=current_tag,
            tag_library=self.library,
            title=f"Use '{formatted}' as Alias under Existing Tag",
            prompt=prompt_text,
            exclude_tags=[current_tag]
        )
        if dialog.exec() and dialog.result_parent_tag:
            parent_tag = dialog.result_parent_tag
            self.library.add_alias(parent_tag, current_tag)

            target_cat = "General"
            for cat, tags in self.library.approved.items():
                if parent_tag in tags:
                    target_cat = cat
                    break

            self.selected_tag = parent_tag
            self.selected_category = target_cat
            self.selected_label.setText(f"Selected: <b>{format_tag(self.selected_tag)}</b> ({self.selected_category})")
            self._refresh_columns()
            self._refresh_alias_panel()
            self.library_updated.emit()
            QMessageBox.information(
                self,
                "Alias Linked",
                f"'{formatted}' is now registered as an alias under '{format_tag(parent_tag)}'!"
            )

    def _clear_search(self):
        """Clear the approved tags search box and return focus."""
        self.search_input.clear()
        self.search_input.setFocus()

    def _clear_blocked_search(self):
        """Clear the blocked tags search box and return focus."""
        self.blocked_search_input.clear()
        self.blocked_search_input.setFocus()

    def _open_add_tag_dialog(self, default_category: str = None):
        """Open the Add New Tag dialog, optionally pre-filled with a category."""
        prefill = ""
        current_search = self.search_input.text().strip()
        if current_search:
            prefill = current_search

        dialog = AddTagDialog(self, self.library, default_category=default_category, prefill_tag=prefill)
        if dialog.exec() and dialog.created_tag:
            self.search_input.clear()
            self.selected_tag = dialog.created_tag
            self.selected_category = dialog.target_category
            self.selected_label.setText(f"Selected: <b>{format_tag(self.selected_tag)}</b> ({self.selected_category})")
            self.move_btn.setEnabled(True)
            self.block_btn.setEnabled(True)
            self.remove_btn.setEnabled(True)
            self._refresh_columns()
            self._refresh_alias_panel()
            self.library_updated.emit()

    def _add_tag_to_category(self, category):
        """Called when clicking the '+' button on a category column header."""
        self._open_add_tag_dialog(default_category=category)

    def _on_move_tag(self):
        if not self.selected_tag:
            return
        tag = self.selected_tag
        old_cat = self.selected_category
        categories = [c for c in sorted(self.library.approved.keys()) if c != old_cat]
        popup = CategoryPickerPopup(self, tag, categories, QCursor.pos())
        if popup.exec() and popup.result_category:
            new_cat = popup.result_category
            self.library.move_tag(tag, new_cat)
            self.selected_category = new_cat
            self.selected_label.setText(f"Selected: <b>{format_tag(self.selected_tag)}</b> ({self.selected_category})")
            self._refresh_columns()
            self._refresh_alias_panel()
            self.library_updated.emit()

    def _on_block_tag(self):
        if not self.selected_tag:
            return
        self.library.block_tag(self.selected_tag)
        self.selected_tag = None
        self.selected_label.setText("No tag selected")
        self.move_btn.setEnabled(False)
        self.block_btn.setEnabled(False)
        self.remove_btn.setEnabled(False)
        self._refresh_columns()
        self._refresh_blocked_list()
        self.library_updated.emit()

    def _init_rules_tab(self):
        layout = QVBoxLayout(self.tab_rules)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        info_lbl = QLabel(
            "Define <b>Tag Rules</b>: when all condition tags are detected, the target tag(s) are also added while keeping the originals."
        )
        info_lbl.setStyleSheet("color: #8b949e; font-size: 12px;")
        info_lbl.setWordWrap(True)
        top_row.addWidget(info_lbl, stretch=1)

        add_rule_btn = QPushButton("➕ Add Rule")
        add_rule_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 14px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
        """)
        add_rule_btn.clicked.connect(self._on_add_rule_clicked)
        top_row.addWidget(add_rule_btn)

        layout.addLayout(top_row)

        self.rules_search = QLineEdit()
        self.rules_search.setPlaceholderText("🔍 Filter rules...")
        self.rules_search.setClearButtonEnabled(True)
        self.rules_search.textChanged.connect(self._refresh_rules_list)
        layout.addWidget(self.rules_search)

        self.rules_list = QListWidget()
        self.rules_list.setStyleSheet("""
            QListWidget {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px;
            }
            QListWidget::item {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
                padding: 8px 12px;
                margin: 3px 0px;
                color: #e6edf3;
                font-family: Consolas;
                font-size: 12px;
            }
            QListWidget::item:selected {
                background-color: rgba(31, 111, 235, 0.2);
                border-color: #58a6ff;
            }
        """)
        self.rules_list.itemDoubleClicked.connect(lambda _: self._on_edit_rule_clicked())
        layout.addWidget(self.rules_list, stretch=1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        edit_rule_btn = QPushButton("✏️ Edit Selected Rule")
        edit_rule_btn.clicked.connect(self._on_edit_rule_clicked)
        bottom_row.addWidget(edit_rule_btn)
        adv_rule_btn = QPushButton("◆ Toggle Advanced")
        adv_rule_btn.clicked.connect(self._on_toggle_rule_advanced)
        bottom_row.addWidget(adv_rule_btn)
        del_btn = QPushButton("🗑 Delete Selected Rule")
        del_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #f85149;
                border: 1px solid #da3633;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(218, 54, 51, 0.2); }
        """)
        del_btn.clicked.connect(self._on_delete_rule_clicked)
        bottom_row.addWidget(del_btn)
        layout.addLayout(bottom_row)

    def _refresh_rules_list(self):
        if not hasattr(self, "rules_list"):
            return
        self.rules_list.clear()
        q = self.rules_search.text().strip().lower() if hasattr(self, "rules_search") else ""
        for idx, rule in enumerate(self.library.get_rules()):
            is_adv = bool(rule.get("advanced", False))
            if not self.show_advanced and is_adv:
                continue
            when_str = " + ".join(format_tag(t) for t in rule.get("when", []))
            add_str = ", ".join(format_tag(t) for t in rule.get("add", []))
            prefix = "◆ " if is_adv else ""
            display = f"{prefix}IF  {when_str}   →   ALSO ADD  {add_str}"
            if q and q not in display.lower():
                continue
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.rules_list.addItem(item)

    def _on_add_rule_clicked(self):
        dlg = TagRuleDialog(self, self.library)
        if dlg.exec() and dlg.result_when and dlg.result_add:
            self.library.add_rule(dlg.result_when, dlg.result_add, advanced=dlg.result_advanced)
            self._refresh_rules_list()
            self._refresh_columns()
            self.library_updated.emit()

    def _on_edit_rule_clicked(self):
        item = self.rules_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        rules = self.library.get_rules()
        if not (0 <= idx < len(rules)):
            return
        dlg = TagRuleDialog(self, self.library, existing_rule=rules[idx])
        if dlg.exec() and dlg.result_when and dlg.result_add:
            self.library.update_rule(idx, dlg.result_when, dlg.result_add, advanced=dlg.result_advanced)
            self._refresh_rules_list()
            self._refresh_columns()
            self.library_updated.emit()

    def _on_toggle_rule_advanced(self):
        item = self.rules_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        self.library.toggle_rule_advanced(idx)
        self._refresh_rules_list()
        self.library_updated.emit()

    def _on_delete_rule_clicked(self):
        item = self.rules_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        self.library.remove_rule(idx)
        self._refresh_rules_list()
        self.library_updated.emit()

    def _init_attributes_tab(self):
        self.custom_attrs_data = load_custom_attributes()
        layout = QVBoxLayout(self.tab_attributes)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.attr_enabled_chk = QCheckBox("Enable Custom Attributes (CLIP)")
        self.attr_enabled_chk.setChecked(self.custom_attrs_data.get("enabled", True))
        self.attr_enabled_chk.setStyleSheet("font-weight: 600; color: #58a6ff;")
        self.attr_enabled_chk.toggled.connect(self._on_attr_settings_changed)
        top_row.addWidget(self.attr_enabled_chk)

        top_row.addWidget(QLabel("Min Confidence:"))
        self.attr_thresh_combo = QComboBox()
        for val in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            self.attr_thresh_combo.addItem(f"{int(val * 100)}%", val)
        cur_t = round(float(self.custom_attrs_data.get("threshold", 0.65)), 2)
        t_idx = self.attr_thresh_combo.findData(cur_t)
        self.attr_thresh_combo.setCurrentIndex(t_idx if t_idx >= 0 else 3)
        self.attr_thresh_combo.currentIndexChanged.connect(self._on_attr_settings_changed)
        top_row.addWidget(self.attr_thresh_combo)

        top_row.addStretch()

        test_clip_btn = QPushButton("🧪 Test CLIP Prompts")
        test_clip_btn.setToolTip("Open interactive CLIP Prompt Tester on sample images")
        test_clip_btn.clicked.connect(self._on_open_clip_tester)
        top_row.addWidget(test_clip_btn)

        add_grp_btn = QPushButton("➕ Add Attribute Group")
        add_grp_btn.setStyleSheet("""
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                font-weight: 600;
                padding: 6px 14px;
                border-radius: 6px;
                border: none;
            }
            QPushButton:hover { background-color: #2ea043; }
        """)
        add_grp_btn.clicked.connect(self._on_add_attr_group)
        top_row.addWidget(add_grp_btn)
        layout.addLayout(top_row)

        info_lbl = QLabel(
            "Uses lightweight ONNX CLIP (<i>Xenova/clip-vit-base-patch32</i>, ~150MB) to detect real-photo attributes "
            "like <b>tight_clothes</b> vs <b>loose_clothes</b> that WD v3 misses."
        )
        info_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
        info_lbl.setWordWrap(True)
        layout.addWidget(info_lbl)

        self.attrs_list = QListWidget()
        self.attrs_list.setStyleSheet("""
            QListWidget {
                background-color: #0d1117;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px;
            }
            QListWidget::item {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
                padding: 8px 12px;
                margin: 3px 0px;
                color: #e6edf3;
                font-size: 12px;
            }
            QListWidget::item:selected {
                background-color: rgba(31, 111, 235, 0.2);
                border-color: #58a6ff;
            }
        """)
        self.attrs_list.itemDoubleClicked.connect(lambda _: self._on_edit_attr_group())
        layout.addWidget(self.attrs_list, stretch=1)

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()
        edit_grp_btn = QPushButton("✏️ Edit Selected Group")
        edit_grp_btn.clicked.connect(self._on_edit_attr_group)
        bottom_row.addWidget(edit_grp_btn)

        toggle_grp_btn = QPushButton("⏯ Toggle Selected On/Off")
        toggle_grp_btn.clicked.connect(self._on_toggle_attr_group)
        bottom_row.addWidget(toggle_grp_btn)

        adv_grp_btn = QPushButton("◆ Toggle Advanced")
        adv_grp_btn.clicked.connect(self._on_toggle_attr_advanced)
        bottom_row.addWidget(adv_grp_btn)

        del_grp_btn = QPushButton("🗑 Delete Selected Group")
        del_grp_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #f85149;
                border: 1px solid #da3633;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(218, 54, 51, 0.2); }
        """)
        del_grp_btn.clicked.connect(self._on_delete_attr_group)
        bottom_row.addWidget(del_grp_btn)
        layout.addLayout(bottom_row)

    def _refresh_attributes_list(self):
        if not hasattr(self, "attrs_list"):
            return
        self.custom_attrs_data = load_custom_attributes()
        self.attrs_list.clear()
        for idx, grp in enumerate(self.custom_attrs_data.get("groups", [])):
            is_adv = bool(grp.get("advanced", False))
            if not self.show_advanced and is_adv:
                continue
            status = "✓ ON" if grp.get("enabled", True) else "○ OFF"
            raw_when = grp.get("when_tags", [])
            if raw_when and all(isinstance(x, str) for x in raw_when):
                when_str = f"When: {', '.join(raw_when)}"
            elif raw_when:
                parts = [f"({', '.join(g)})" for g in raw_when if isinstance(g, (list, tuple)) and g]
                when_str = f"When: {' AND '.join(parts)}" if parts else "Always"
            else:
                when_str = "Always"
            exclude_list = grp.get("exclude_tags", [])
            if exclude_list:
                when_str += f"  |  NOR: {', '.join(exclude_list)}"
            replace_list = grp.get("replace_tags", [])
            if replace_list:
                when_str += f"  |  Replace: {', '.join(replace_list)}"
            if isinstance(grp.get("gate_check"), dict) and (grp["gate_check"].get("yes_prompt") or "").strip():
                when_str += "  |  Gate"
            opts = "  vs  ".join(f"{o.get('tag') or '(no tag)'} (\"{o['prompt']}\")" for o in grp.get("options", []))
            prefix = "◆ " if is_adv else ""
            item = QListWidgetItem(f"{prefix}{grp.get('name', 'Group')}  [{status}]  [{when_str}]:   {opts}")
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.attrs_list.addItem(item)

    def _on_open_clip_tester(self):
        opts = None
        gate = None
        item = self.attrs_list.currentItem()
        if item:
            idx = item.data(Qt.ItemDataRole.UserRole)
            groups = self.custom_attrs_data.get("groups", [])
            if 0 <= idx < len(groups):
                opts = groups[idx].get("options", [])
                gate = groups[idx].get("gate_check")
        thresh = float(self.attr_thresh_combo.currentData() or 0.65)
        dlg = ClipPromptTesterDialog(self, options=opts, gate_check=gate, threshold=thresh, apply_mode=False)
        dlg.exec()

    def _on_attr_settings_changed(self):
        self.custom_attrs_data["enabled"] = self.attr_enabled_chk.isChecked()
        self.custom_attrs_data["threshold"] = float(self.attr_thresh_combo.currentData() or 0.65)
        save_custom_attributes(self.custom_attrs_data)
        self.library_updated.emit()

    def _on_add_attr_group(self):
        dlg = AttributeGroupDialog(self, self.library)
        if dlg.exec() and dlg.result_group:
            self.custom_attrs_data.setdefault("groups", []).append(dlg.result_group)
            save_custom_attributes(self.custom_attrs_data)
            self._refresh_attributes_list()
            self._refresh_columns()
            self.library_updated.emit()

    def _on_edit_attr_group(self):
        item = self.attrs_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        groups = self.custom_attrs_data.get("groups", [])
        if not (0 <= idx < len(groups)):
            return
        dlg = AttributeGroupDialog(self, self.library, existing_group=groups[idx])
        if dlg.exec() and dlg.result_group:
            groups[idx] = dlg.result_group
            save_custom_attributes(self.custom_attrs_data)
            self._refresh_attributes_list()
            self._refresh_columns()
            self.library_updated.emit()

    def _on_toggle_attr_group(self):
        item = self.attrs_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        groups = self.custom_attrs_data.get("groups", [])
        if 0 <= idx < len(groups):
            groups[idx]["enabled"] = not groups[idx].get("enabled", True)
            save_custom_attributes(self.custom_attrs_data)
            self._refresh_attributes_list()
            self.library_updated.emit()

    def _on_toggle_attr_advanced(self):
        item = self.attrs_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        groups = self.custom_attrs_data.get("groups", [])
        if 0 <= idx < len(groups):
            new_state = not bool(groups[idx].get("advanced", False))
            if new_state:
                groups[idx]["advanced"] = True
            else:
                groups[idx].pop("advanced", None)
            save_custom_attributes(self.custom_attrs_data)
            self._refresh_attributes_list()
            self.library_updated.emit()

    def _on_delete_attr_group(self):
        item = self.attrs_list.currentItem()
        if not item:
            return
        idx = item.data(Qt.ItemDataRole.UserRole)
        groups = self.custom_attrs_data.get("groups", [])
        if 0 <= idx < len(groups):
            groups.pop(idx)
            save_custom_attributes(self.custom_attrs_data)
            self._refresh_attributes_list()
            self.library_updated.emit()

    def _on_remove_tag(self):
        if not self.selected_tag:
            return
        self.library.remove_approved(self.selected_tag)
        self.selected_tag = None
        self.selected_label.setText("No tag selected")
        self.move_btn.setEnabled(False)
        self.block_btn.setEnabled(False)
        self.remove_btn.setEnabled(False)
        self._refresh_columns()
        self.library_updated.emit()

    def _on_add_category(self):
        """Prompt to create a new category in the approved library."""
        name, ok = QInputDialog.getText(
            self,
            "Add Category",
            "Enter new category name (e.g. Objects, Lighting, Atmosphere):",
            QLineEdit.EchoMode.Normal,
            ""
        )
        if ok and name:
            cat_name = name.strip()
            if not cat_name:
                return
            existing_lower = [c.lower() for c in self.library.approved.keys()]
            if cat_name.lower() in existing_lower:
                QMessageBox.warning(self, "Category Exists", f"A category named '{cat_name}' already exists.")
                return
            self.library.add_category(cat_name)
            self._refresh_columns()
            self.library_updated.emit()

    def _remove_category(self, category: str):
        """Prompt to confirm and delete a category."""
        tags_count = len(self.library.approved.get(category, {}))
        if tags_count > 0:
            reply = QMessageBox.question(
                self,
                f"Delete Category '{category}'",
                f"Are you sure you want to delete the category <b>'{category}'</b>?<br><br>"
                f"⚠️ This will permanently remove all <b>{tags_count}</b> approved tags "
                f"and their aliases in this category.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
        else:
            reply = QMessageBox.question(
                self,
                f"Delete Category '{category}'",
                f"Are you sure you want to delete the empty category <b>'{category}'</b>?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )

        if reply == QMessageBox.StandardButton.Yes:
            if self.selected_category == category:
                self.selected_tag = None
                self.selected_category = None
                self.selected_label.setText("No tag selected")
                self.move_btn.setEnabled(False)
                self.block_btn.setEnabled(False)
                self.remove_btn.setEnabled(False)

            self.library.remove_category(category)
            self._refresh_columns()
            self._refresh_alias_panel()
            self.library_updated.emit()

    def _rename_category(self, category: str):
        """Prompt to rename an existing category."""
        new_name, ok = QInputDialog.getText(
            self,
            f"Rename Category '{category}'",
            "Enter new category name:",
            QLineEdit.EchoMode.Normal,
            category
        )
        if ok and new_name:
            clean_name = new_name.strip()
            if not clean_name or clean_name == category:
                return
            existing_lower = [c.lower() for c in self.library.approved.keys() if c != category]
            if clean_name.lower() in existing_lower:
                QMessageBox.warning(self, "Category Exists", f"A category named '{clean_name}' already exists.")
                return
            if self.library.rename_category(category, clean_name):
                if self.selected_category == category:
                    self.selected_category = clean_name
                    self.selected_label.setText(f"Selected: <b>{format_tag(self.selected_tag)}</b> ({self.selected_category})")
                self._refresh_columns()
                self._refresh_alias_panel()
                self.library_updated.emit()

    def _show_category_menu(self, category: str, global_pos: QPoint):
        """Show context menu for a category column."""
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #161b22;
                border: 1px solid #30363d;
                color: #e6edf3;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 16px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)
        add_act = menu.addAction(f"+ Add Tag to '{category}'")
        rename_act = menu.addAction(f"✏️ Rename Category '{category}'...")
        menu.addSeparator()
        del_act = menu.addAction(f"🗑 Delete Category '{category}'")

        action = menu.exec(global_pos)
        if action == add_act:
            self._add_tag_to_category(category)
        elif action == rename_act:
            self._rename_category(category)
        elif action == del_act:
            self._remove_category(category)

    # ── TAB 2: Blocked / Disabled Tags Setup ──────────────────────────────────

    def _init_blocked_tab(self):
        tab_layout = QVBoxLayout(self.tab_blocked)
        tab_layout.setContentsMargins(12, 12, 12, 12)
        tab_layout.setSpacing(10)

        # Top Bar: Search, Stats, Actions
        top_bar = QHBoxLayout()

        self.blocked_search_input = QLineEdit()
        self.blocked_search_input.setPlaceholderText("🔍 Filter blocked / disabled tags...")
        self.blocked_search_input.setMinimumWidth(240)
        self.blocked_search_input.setClearButtonEnabled(True)
        self.blocked_search_input.textChanged.connect(self._refresh_blocked_list)
        top_bar.addWidget(self.blocked_search_input)

        self.clear_blocked_search_btn = QPushButton("✕ Clear")
        self.clear_blocked_search_btn.setToolTip("Clear filter query")
        self.clear_blocked_search_btn.setFixedHeight(30)
        self.clear_blocked_search_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #30363d;
                color: #e6edf3;
            }
        """)
        self.clear_blocked_search_btn.clicked.connect(self._clear_blocked_search)
        top_bar.addWidget(self.clear_blocked_search_btn)

        self.blocked_count_label = QLabel("0 blocked tags")
        self.blocked_count_label.setStyleSheet("color: #da3633; font-weight: 600;")
        top_bar.addWidget(self.blocked_count_label)

        top_bar.addStretch()

        self.new_block_input = QLineEdit()
        self.new_block_input.setPlaceholderText("Tag to block...")
        self.new_block_input.setFixedWidth(180)
        self.new_block_input.returnPressed.connect(self._on_add_blocked_tag)
        top_bar.addWidget(self.new_block_input)

        add_block_btn = QPushButton("+ Block Tag")
        add_block_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(218, 54, 51, 0.13);
                color: #f85149;
                border: 1px solid #da3633;
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #da3633;
                color: #ffffff;
            }
        """)
        add_block_btn.clicked.connect(self._on_add_blocked_tag)
        top_bar.addWidget(add_block_btn)

        self.unblock_btn = QPushButton("✓ Unblock / Enable Tag")
        self.unblock_btn.setEnabled(False)
        self.unblock_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(35, 134, 54, 0.13);
                color: #3fb950;
                border: 1px solid #2ea043;
                border-radius: 6px;
                padding: 6px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #238636;
                color: #ffffff;
            }
            QPushButton:disabled {
                background-color: #21262d;
                border-color: #30363d;
                color: #484f58;
            }
        """)
        self.unblock_btn.clicked.connect(self._on_unblock_selected_tag)
        top_bar.addWidget(self.unblock_btn)

        self.move_to_approved_btn = QPushButton("📁 Move to Category...")
        self.move_to_approved_btn.setEnabled(False)
        self.move_to_approved_btn.clicked.connect(self._on_move_blocked_to_category)
        top_bar.addWidget(self.move_to_approved_btn)

        tab_layout.addLayout(top_bar)

        # Blocked Tags List
        self.blocked_list = QListWidget()
        self.blocked_list.setStyleSheet("""
            QListWidget {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
                padding: 6px;
            }
            QListWidget::item {
                background-color: #21262d;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 8px 12px;
                margin: 2px 4px;
                color: #f85149;
                font-family: Consolas;
                font-size: 12px;
            }
            QListWidget::item:hover {
                background-color: #30363d;
                border-color: #da3633;
            }
            QListWidget::item:selected {
                background-color: rgba(218, 54, 51, 0.2);
                border-color: #f85149;
                color: #ffffff;
            }
        """)
        self.blocked_list.itemClicked.connect(self._on_blocked_item_clicked)
        self.blocked_list.itemDoubleClicked.connect(lambda item: self._on_unblock_selected_tag())
        tab_layout.addWidget(self.blocked_list)

        hint_label = QLabel("Tip: Double-click any tag above to quickly unblock it. Blocked tags are automatically suppressed during AI analysis.")
        hint_label.setStyleSheet("color: #8b949e; font-size: 11px; font-style: italic;")
        tab_layout.addWidget(hint_label)

    def _refresh_blocked_list(self):
        """Populate blocked tags list according to search filter."""
        self.blocked_list.clear()
        query = self.blocked_search_input.text().strip().lower().replace("_", " ")

        all_blocked = sorted(list(self.library.blocked))
        matching = [t for t in all_blocked if not query or query in t.lower().replace("_", " ")]

        for tag in matching:
            item = QListWidgetItem(f"✕  {format_tag(tag)}")
            item.setData(Qt.ItemDataRole.UserRole, tag)
            self.blocked_list.addItem(item)

        total = len(self.library.blocked)
        if query:
            self.blocked_count_label.setText(f"{len(matching)} of {total} blocked tags")
        else:
            self.blocked_count_label.setText(f"{total} blocked tags")

        self.unblock_btn.setEnabled(False)
        self.move_to_approved_btn.setEnabled(False)

    def _on_blocked_item_clicked(self, item: QListWidgetItem):
        self.unblock_btn.setEnabled(True)
        self.move_to_approved_btn.setEnabled(True)

    def _on_add_blocked_tag(self):
        text = self.new_block_input.text().strip()
        if not text:
            return
        self.library.block_tag(text)
        self.new_block_input.clear()
        self._refresh_blocked_list()
        self._refresh_columns()
        self.library_updated.emit()

    def _on_unblock_selected_tag(self):
        item = self.blocked_list.currentItem()
        if not item:
            return
        tag = item.data(Qt.ItemDataRole.UserRole)
        self.library.unblock_tag(tag)
        self._refresh_blocked_list()
        self._refresh_columns()
        self.library_updated.emit()

    def _on_move_blocked_to_category(self):
        item = self.blocked_list.currentItem()
        if not item:
            return
        tag = item.data(Qt.ItemDataRole.UserRole)
        categories = sorted(self.library.approved.keys()) or ["General"]
        popup = CategoryPickerPopup(self, tag, categories, QCursor.pos())
        if popup.exec() and popup.result_category:
            self.library.approve_tag(tag, popup.result_category)
            self._refresh_blocked_list()
            self._refresh_columns()
            self.library_updated.emit()


# ── Main Application Window ──────────────────────────────────────────────────

class AutoPhotoTaggerApp(QMainWindow):
    """Main PyQt6 Application Window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Auto Photo Tagger {APP_BUILD_STRING}")
        if APP_ICON_PNG.exists():
            self.setWindowIcon(QIcon(str(APP_ICON_PNG)))
        self.resize(1440, 880)

        # State
        self.config = self._load_config()
        self.image_paths = []
        self.results = {}
        self.processed_tags = {}
        self.edited_tags = {}
        self.manual_tags = {}
        self.skipped_tags = {}
        self.existing_tags = {}
        self.thumbnail_cache = {}
        self.selected_path = None
        self.is_processing = False
        if "translated_display_mode" in self.config:
            self.translated_display_mode = self.config.get("translated_display_mode", "in_categories")
        else:
            self.translated_display_mode = "in_categories" if self.config.get("show_translated_in_categories", True) else "below"
        self.advanced_tags_enabled = self.config.get("advanced_tags_enabled", True)
        self.always_replace_on_drop = self.config.get("always_replace_on_drop", False)
        self.analyze_on_load = self.config.get("analyze_on_load", False)
        self.setAcceptDrops(True)

        # Thread Pool for thumbnail loading
        self.thread_pool = QThreadPool.globalInstance()
        self.thread_pool.setMaxThreadCount(8)

        # Core Engines
        model_choice = self.config.get("model", DEFAULT_MODEL)
        threshold_val = self.config.get("threshold", 0.35)
        self.engine = TaggerEngine(
            model_key=model_choice,
            general_threshold=threshold_val,
            batch_size=16,
            use_gpu=True,
        )
        self.tag_library = TagLibrary()
        self.clip_engine = ClipAttributeEngine()
        self.custom_attributes = load_custom_attributes()

        exif_path = self.config.get("exiftool_path")
        try:
            self.metadata_handler = MetadataHandler(exiftool_path=exif_path)
            if self.metadata_handler.exiftool_path and not exif_path:
                self.config["exiftool_path"] = self.metadata_handler.exiftool_path
                self._save_config()
        except Exception:
            self.metadata_handler = None

        # Build UI
        self._init_ui()

        # Load engine in background
        self._init_engine_background()

    def _load_config(self) -> dict:
        defaults = {
            "threshold": 0.35,
            "model": DEFAULT_MODEL,
            "exiftool_path": "",
            "thumbnail_size": 60,
            "show_thumbnails": True,
            "preview_orientation": "vertical",
            "translated_display_mode": "in_categories",
            "advanced_tags_enabled": True,
            "always_replace_on_drop": False,
            "analyze_on_load": False,
        }
        if CONFIG_FILE.exists():
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    defaults.update(data)
            except Exception:
                pass
        return defaults

    def _save_config(self):
        try:
            CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2)
        except Exception:
            pass

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # ── 1. Top Controls Bar ──────────────────────────────────────────
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        # Title / Logo & Build Badge
        logo_container = QWidget()
        logo_layout = QHBoxLayout(logo_container)
        logo_layout.setContentsMargins(0, 0, 4, 0)
        logo_layout.setSpacing(6)

        if APP_ICON_PNG.exists():
            icon_lbl = QLabel()
            icon_pix = QPixmap(str(APP_ICON_PNG)).scaled(
                22, 22, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            icon_lbl.setPixmap(icon_pix)
            logo_layout.addWidget(icon_lbl)
            logo_label = QLabel("<b>Auto Photo Tagger</b>")
        else:
            logo_label = QLabel("⚡ <b>Auto Photo Tagger</b>")

        logo_label.setStyleSheet("font-size: 15px; color: #58a6ff;")
        logo_layout.addWidget(logo_label)

        top_bar.addWidget(logo_container)

        # Action Buttons
        self.folder_btn = QPushButton("📁 Select Folder")
        self.folder_btn.clicked.connect(self._select_folder)
        top_bar.addWidget(self.folder_btn)

        # Advanced Tags Global Toggle
        self.advanced_toggle_btn = QPushButton("◆ Advanced: ON" if self.advanced_tags_enabled else "◇ Advanced: OFF")
        self.advanced_toggle_btn.setCheckable(True)
        self.advanced_toggle_btn.setChecked(self.advanced_tags_enabled)
        self.advanced_toggle_btn.setToolTip(
            "Enable or disable Advanced Tags:\n"
            "• ON: Highlighted in violet, shown in Detected Tags & Library, and included when writing\n"
            "• OFF: Hidden from Detected Tags & Library and excluded from writing to images"
        )
        self.advanced_toggle_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 5px 11px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                border-color: #f85149;
                color: #f85149;
            }
            QPushButton:checked {
                background-color: rgba(218, 54, 51, 0.13);
                color: #f85149;
                border: 1px solid #f85149;
            }
        """)
        self.advanced_toggle_btn.toggled.connect(self._on_advanced_tags_toggled)
        top_bar.addWidget(self.advanced_toggle_btn)

        # Clear All Unmatched Tags Button
        self.clear_all_nonmatching_btn = QPushButton("✕ Clear Unmatched")
        self.clear_all_nonmatching_btn.setToolTip("Grey out all non-matching existing tags across every image in the list")
        self.clear_all_nonmatching_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #2dd4bf;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 5px 11px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(45, 212, 191, 0.14);
                border-color: #2dd4bf;
            }
            QPushButton:disabled {
                color: #484f58;
                border-color: #21262d;
                background-color: transparent;
            }
        """)
        self.clear_all_nonmatching_btn.clicked.connect(self._clear_non_matching_all_images)
        top_bar.addWidget(self.clear_all_nonmatching_btn)

        top_bar.addStretch()

        # View Switcher (Workspace vs Library — centered & prominent)
        self.view_btn = QPushButton("📚 Tag Libraries")
        self.view_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view_btn.setStyleSheet("""
            QPushButton {
                background-color: rgba(88, 166, 255, 0.16);
                color: #79c0ff;
                border: 1.5px solid #58a6ff;
                border-radius: 7px;
                padding: 6px 20px;
                font-size: 13px;
                font-weight: 700;
            }
            QPushButton:hover {
                background-color: rgba(88, 166, 255, 0.28);
                color: #ffffff;
                border-color: #79c0ff;
            }
            QPushButton:pressed {
                background-color: rgba(88, 166, 255, 0.36);
            }
        """)
        self.view_btn.clicked.connect(self._toggle_view)
        top_bar.addWidget(self.view_btn)

        top_bar.addStretch()

        # Analyze & Write Tags Buttons (positioned at far right of top bar)
        self.analyze_btn = QPushButton("⚡ Analyze Batch")
        self.analyze_btn.setProperty("class", "primary")
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.clicked.connect(self._start_batch_analysis)
        top_bar.addWidget(self.analyze_btn)

        self.write_btn = QPushButton("💾 Write Tags to Images")
        self.write_btn.setProperty("class", "accent")
        self.write_btn.setEnabled(False)
        self.write_btn.clicked.connect(self._start_batch_write)
        top_bar.addWidget(self.write_btn)

        main_layout.addLayout(top_bar)

        # ── 2. Central Content Stack (Tagger View vs Library Manager) ─────
        self.content_stack = QStackedWidget()

        # PAGE 0: Tagger Workspace
        self.workspace_widget = QWidget()
        ws_layout = QHBoxLayout(self.workspace_widget)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel: Image List & View Settings
        left_panel = QFrame()
        left_panel.setProperty("class", "panel")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(8)

        # Row 1: Header (count, select all, clear)
        left_header = QHBoxLayout()
        self.image_count_label = QLabel("No images loaded")
        self.image_count_label.setStyleSheet("font-weight: bold; color: #e6edf3;")
        left_header.addWidget(self.image_count_label)
        left_header.addStretch()

        self.select_all_btn = QPushButton("Select All")
        self.select_all_btn.setFixedHeight(26)
        self.select_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #30363d;
                border-color: #58a6ff;
            }
        """)
        self.select_all_btn.clicked.connect(self._toggle_select_all)
        left_header.addWidget(self.select_all_btn)

        self.clear_btn = QPushButton("✕ Clear")
        self.clear_btn.setFixedHeight(26)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(218, 54, 51, 0.13);
                color: #f85149;
                border-color: #da3633;
            }
        """)
        self.clear_btn.clicked.connect(self._clear_images)
        left_header.addWidget(self.clear_btn)

        left_layout.addLayout(left_header)

        # Row 2: Filter buttons under image count (All, Pending, Adv, Unmatched + Clear All Unmatched)
        filter_row_layout = QHBoxLayout()
        filter_row_layout.setContentsMargins(0, 0, 0, 0)
        filter_row_layout.setSpacing(6)

        self.filter_all_btn = QPushButton("All")
        self.filter_all_btn.setCheckable(True)
        self.filter_all_btn.setChecked(True)
        self.filter_all_btn.setFixedHeight(24)
        self.filter_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #30363d;
                color: #e6edf3;
            }
            QPushButton:checked {
                background-color: rgba(31, 111, 235, 0.2);
                color: #58a6ff;
                border: 1px solid #388bfd;
                font-weight: bold;
            }
        """)
        self.filter_all_btn.setToolTip("Show all loaded images")
        self.filter_all_btn.clicked.connect(self._show_all_images_filter)
        filter_row_layout.addWidget(self.filter_all_btn)

        self.filter_pending_btn = QPushButton("⚠️ Pending")
        self.filter_pending_btn.setCheckable(True)
        self.filter_pending_btn.setFixedHeight(24)
        self.filter_pending_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(210, 153, 34, 0.13);
                color: #f0883e;
                border-color: #d29922;
            }
            QPushButton:checked {
                background-color: rgba(210, 153, 34, 0.2);
                color: #f0883e;
                border: 1px solid #d29922;
                font-weight: bold;
            }
        """)
        self.filter_pending_btn.setToolTip("Filter list to view only images with unapproved pending tags")
        self.filter_pending_btn.toggled.connect(self._toggle_pending_filter)
        filter_row_layout.addWidget(self.filter_pending_btn)

        self.filter_advanced_btn = QPushButton("◆ Adv")
        self.filter_advanced_btn.setCheckable(True)
        self.filter_advanced_btn.setFixedHeight(24)
        self.filter_advanced_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(218, 54, 51, 0.13);
                color: #f85149;
                border-color: #f85149;
            }
            QPushButton:checked {
                background-color: rgba(218, 54, 51, 0.2);
                color: #f85149;
                border: 1px solid #f85149;
                font-weight: bold;
            }
        """)
        self.filter_advanced_btn.setToolTip("Filter list to view only images with detected advanced tags")
        self.filter_advanced_btn.toggled.connect(self._toggle_advanced_filter)
        self.filter_advanced_btn.setVisible(self.advanced_tags_enabled)
        filter_row_layout.addWidget(self.filter_advanced_btn)

        self.filter_unmatched_btn = QPushButton("≠ Unmatched")
        self.filter_unmatched_btn.setCheckable(True)
        self.filter_unmatched_btn.setFixedHeight(24)
        self.filter_unmatched_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(45, 212, 191, 0.14);
                color: #2dd4bf;
                border-color: #2dd4bf;
            }
            QPushButton:checked {
                background-color: rgba(45, 212, 191, 0.22);
                color: #2dd4bf;
                border: 1px solid #2dd4bf;
                font-weight: bold;
            }
        """)
        self.filter_unmatched_btn.setToolTip("Filter list to view only images with existing tags not in newly detected tags")
        self.filter_unmatched_btn.toggled.connect(self._toggle_unmatched_filter)
        filter_row_layout.addWidget(self.filter_unmatched_btn)

        self.filter_existing_btn = QPushButton("🏷️ Existing")
        self.filter_existing_btn.setCheckable(True)
        self.filter_existing_btn.setFixedHeight(24)
        self.filter_existing_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 8px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(56, 139, 253, 0.14);
                color: #58a6ff;
                border-color: #388bfd;
            }
            QPushButton:checked {
                background-color: rgba(56, 139, 253, 0.22);
                color: #58a6ff;
                border: 1px solid #58a6ff;
                font-weight: bold;
            }
        """)
        self.filter_existing_btn.setToolTip("Filter list to view only images that have existing metadata tags on file")
        self.filter_existing_btn.toggled.connect(self._toggle_existing_filter)
        filter_row_layout.addWidget(self.filter_existing_btn)

        filter_row_layout.addStretch()

        left_layout.addLayout(filter_row_layout)

        # Row 2b: Checkboxes to toggle visibility of each flag badge in the file list
        flags_row_layout = QHBoxLayout()
        flags_row_layout.setContentsMargins(0, 0, 0, 0)
        flags_row_layout.setSpacing(10)

        flags_lbl = QLabel("Flags:")
        flags_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        flags_row_layout.addWidget(flags_lbl)

        self.show_flag_pending_chk = QCheckBox("Pending")
        self.show_flag_pending_chk.setChecked(self.config.get("show_flag_pending", True))
        self.show_flag_pending_chk.setStyleSheet("font-size: 11px; color: #f0883e;")
        self.show_flag_pending_chk.setToolTip("Show/hide Pending tag badge in file list")
        self.show_flag_pending_chk.toggled.connect(lambda c: self._on_flag_visibility_toggled("show_flag_pending", c))
        flags_row_layout.addWidget(self.show_flag_pending_chk)

        self.show_flag_adv_chk = QCheckBox("Adv")
        self.show_flag_adv_chk.setChecked(self.config.get("show_flag_adv", True))
        self.show_flag_adv_chk.setStyleSheet("font-size: 11px; color: #f85149;")
        self.show_flag_adv_chk.setToolTip("Show/hide Advanced tag badge in file list")
        self.show_flag_adv_chk.toggled.connect(lambda c: self._on_flag_visibility_toggled("show_flag_adv", c))
        flags_row_layout.addWidget(self.show_flag_adv_chk)

        self.show_flag_unmatched_chk = QCheckBox("Unmatched")
        self.show_flag_unmatched_chk.setChecked(self.config.get("show_flag_unmatched", True))
        self.show_flag_unmatched_chk.setStyleSheet("font-size: 11px; color: #2dd4bf;")
        self.show_flag_unmatched_chk.setToolTip("Show/hide Unmatched existing tag badge in file list")
        self.show_flag_unmatched_chk.toggled.connect(lambda c: self._on_flag_visibility_toggled("show_flag_unmatched", c))
        flags_row_layout.addWidget(self.show_flag_unmatched_chk)

        self.show_flag_existing_chk = QCheckBox("Existing")
        self.show_flag_existing_chk.setChecked(self.config.get("show_flag_existing", True))
        self.show_flag_existing_chk.setStyleSheet("font-size: 11px; color: #58a6ff;")
        self.show_flag_existing_chk.setToolTip("Show/hide Existing tag count badge in file list")
        self.show_flag_existing_chk.toggled.connect(lambda c: self._on_flag_visibility_toggled("show_flag_existing", c))
        flags_row_layout.addWidget(self.show_flag_existing_chk)

        self.show_flag_detected_chk = QCheckBox("Detected")
        self.show_flag_detected_chk.setChecked(self.config.get("show_flag_detected", True))
        self.show_flag_detected_chk.setStyleSheet("font-size: 11px; color: #3fb950;")
        self.show_flag_detected_chk.setToolTip("Show/hide detected tag count badge (✓ N) in file list")
        self.show_flag_detected_chk.toggled.connect(lambda c: self._on_flag_visibility_toggled("show_flag_detected", c))
        flags_row_layout.addWidget(self.show_flag_detected_chk)

        flags_row_layout.addStretch()
        left_layout.addLayout(flags_row_layout)

        show_thumbs_cfg = self.config.get("show_thumbnails", True)
        saved_size = self.config.get("thumbnail_size", 60)
        initial_size = saved_size if show_thumbs_cfg else 0

        self.image_list = DropListWidget()
        self.image_list.setItemDelegate(ImageListDelegate(self.image_list))
        self.image_list.setIconSize(QSize(initial_size, initial_size) if initial_size > 0 else QSize(0, 0))
        self.image_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.image_list.itemClicked.connect(self._on_image_selected)
        self.image_list.currentItemChanged.connect(self._on_current_item_changed)
        self.image_list.files_dropped.connect(self._handle_dropped_paths)
        left_layout.addWidget(self.image_list)

        # Bottom of file list: Thumbnail Size dropdown (with None)
        view_settings_layout = QHBoxLayout()
        view_settings_layout.setContentsMargins(0, 0, 0, 0)
        view_settings_layout.setSpacing(8)

        size_lbl = QLabel("Thumbnails:")
        size_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        view_settings_layout.addWidget(size_lbl)

        self.thumb_size_combo = QComboBox()
        self.thumb_size_combo.setFixedHeight(26)
        self.thumb_size_combo.setStyleSheet("QComboBox { padding: 2px 8px; font-size: 11px; min-height: 22px; }")
        self.thumb_size_combo.addItem("None", 0)
        self.thumb_size_combo.addItem("36px (Compact)", 36)
        self.thumb_size_combo.addItem("48px (Small)", 48)
        self.thumb_size_combo.addItem("60px (Default)", 60)
        self.thumb_size_combo.addItem("80px (Medium)", 80)
        self.thumb_size_combo.addItem("100px (Large)", 100)
        self.thumb_size_combo.addItem("128px (Extra Large)", 128)

        idx = self.thumb_size_combo.findData(initial_size)
        if idx >= 0:
            self.thumb_size_combo.setCurrentIndex(idx)
        else:
            self.thumb_size_combo.setCurrentIndex(3)

        self.thumb_size_combo.currentIndexChanged.connect(self._apply_thumbnail_settings)
        view_settings_layout.addWidget(self.thumb_size_combo)
        view_settings_layout.addStretch()
        left_layout.addLayout(view_settings_layout)

        splitter.addWidget(left_panel)

        # Right Panel: Image Preview & Tag Editor with resizable drag divider
        right_panel = QFrame()
        right_panel.setProperty("class", "panel")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(6)

        saved_orient_str = self.config.get("preview_orientation", "vertical")
        initial_orient = Qt.Orientation.Horizontal if saved_orient_str == "horizontal" else Qt.Orientation.Vertical
        self.editor_splitter = QSplitter(initial_orient)
        self.editor_splitter.setChildrenCollapsible(False)
        self.editor_splitter.splitterMoved.connect(lambda: self.preview_widget._update_scaled_pixmap())

        # ── 1. Preview Container ─────────────────────────────────────
        self.preview_container = QWidget()
        prev_container_layout = QVBoxLayout(self.preview_container)
        prev_container_layout.setContentsMargins(0, 0, 0, 0)
        prev_container_layout.setSpacing(6)

        prev_header = QHBoxLayout()
        prev_header.setContentsMargins(0, 0, 10, 4)
        prev_title = QLabel("<b>Image Preview</b>")
        prev_title.setStyleSheet("color: #e6edf3; font-size: 13px; background: transparent;")
        prev_header.addWidget(prev_title)

        prev_header.addStretch()

        self.rotate_left_btn = QPushButton("↺")
        self.rotate_left_btn.setFixedSize(28, 26)
        self.rotate_left_btn.setToolTip("Rotate image 90° left and save to file (preserves modified date)")
        self.rotate_left_btn.setEnabled(False)
        self.rotate_left_btn.clicked.connect(lambda: self._transform_current_image(rot_delta=-90))
        prev_header.addWidget(self.rotate_left_btn)

        self.rotate_right_btn = QPushButton("↻")
        self.rotate_right_btn.setFixedSize(28, 26)
        self.rotate_right_btn.setToolTip("Rotate image 90° right and save to file (preserves modified date)")
        self.rotate_right_btn.setEnabled(False)
        self.rotate_right_btn.clicked.connect(lambda: self._transform_current_image(rot_delta=90))
        prev_header.addWidget(self.rotate_right_btn)

        self.flip_h_btn = QPushButton("⇄")
        self.flip_h_btn.setFixedSize(28, 26)
        self.flip_h_btn.setToolTip("Flip image horizontally and save to file (preserves modified date)")
        self.flip_h_btn.setEnabled(False)
        self.flip_h_btn.clicked.connect(lambda: self._transform_current_image(flip_h=True))
        prev_header.addWidget(self.flip_h_btn)

        self.open_folder_btn = QPushButton("📂")
        self.open_folder_btn.setFixedSize(28, 26)
        self.open_folder_btn.setToolTip("Open containing folder")
        self.open_folder_btn.setEnabled(False)
        self.open_folder_btn.clicked.connect(self._open_containing_folder)
        prev_header.addWidget(self.open_folder_btn)

        self.quick_analyze_btn = QPushButton("⚡ Analyze Current Image")
        self.quick_analyze_btn.setFixedHeight(26)
        self.quick_analyze_btn.setToolTip("Analyze tags for only the currently viewed image")
        self.quick_analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #3fb950;
                border: 1px solid #2ea043;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(46, 160, 67, 0.16);
                border-color: #3fb950;
            }
            QPushButton:disabled { background-color: transparent; color: #484f58; border-color: #21262d; }
        """)
        self.quick_analyze_btn.setEnabled(False)
        self.quick_analyze_btn.clicked.connect(self._start_single_analysis)
        prev_header.addWidget(self.quick_analyze_btn)

        self.quick_write_btn = QPushButton("💾 Write Current Image")
        self.quick_write_btn.setFixedHeight(26)
        self.quick_write_btn.setToolTip("Write active tags to only the currently viewed image")
        self.quick_write_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #58a6ff;
                border: 1px solid #388bfd;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(56, 139, 253, 0.16);
                border-color: #79c0ff;
            }
            QPushButton:disabled { background-color: transparent; color: #484f58; border-color: #21262d; }
        """)
        self.quick_write_btn.setEnabled(False)
        self.quick_write_btn.clicked.connect(self._start_single_write)
        prev_header.addWidget(self.quick_write_btn)
        prev_container_layout.addLayout(prev_header)

        self.preview_widget = ImagePreviewWidget()
        self.preview_widget.files_dropped.connect(self._handle_dropped_paths)
        prev_container_layout.addWidget(self.preview_widget)

        self.editor_splitter.addWidget(self.preview_container)

        # ── 2. Tag Editor Container ──────────────────────────────────
        self.tag_editor_container = QWidget()
        tag_edit_layout = QVBoxLayout(self.tag_editor_container)
        tag_edit_layout.setContentsMargins(12, 0, 8, 0)
        tag_edit_layout.setSpacing(6)

        # Tag Section Header (Row 1: Title and Toggle - aligned with Image Preview header)
        header_top_row = QHBoxLayout()
        header_top_row.setContentsMargins(0, 0, 0, 4)
        tag_title = QLabel("<b>Detected Tags</b>")
        tag_title.setStyleSheet("font-size: 13px; color: #e6edf3; background: transparent;")
        header_top_row.addWidget(tag_title)

        header_top_row.addSpacing(14)

        trans_lbl = QLabel("Translated:")
        trans_lbl.setStyleSheet("color: #bc8cff; font-size: 11px; background: transparent;")
        header_top_row.addWidget(trans_lbl)

        self.translated_mode_combo = QComboBox()
        self.translated_mode_combo.setFixedHeight(26)
        self.translated_mode_combo.setStyleSheet("QComboBox { padding: 2px 8px; font-size: 11px; min-height: 22px; }")
        self.translated_mode_combo.addItem("Show in Categories", "in_categories")
        self.translated_mode_combo.addItem("Show Below Categories", "below")
        self.translated_mode_combo.addItem("Show in Both", "both")
        self.translated_mode_combo.setToolTip(
            "Choose where alias-translated tags appear:\n"
            "• Show in Categories: Show final translated tag in purple inside each category\n"
            "• Show Below Categories: Show final tag in categories and orig → final in a section below\n"
            "• Show in Both: Show final tag in categories AND orig → final in the section below"
        )
        trans_idx = self.translated_mode_combo.findData(self.translated_display_mode)
        self.translated_mode_combo.setCurrentIndex(trans_idx if trans_idx >= 0 else 0)
        self.translated_mode_combo.currentIndexChanged.connect(self._on_translated_view_changed)
        header_top_row.addWidget(self.translated_mode_combo)

        header_top_row.addStretch()

        size_lbl = QLabel("Tag Size:")
        size_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        header_top_row.addWidget(size_lbl)

        self.tag_size_combo = QComboBox()
        self.tag_size_combo.setFixedHeight(26)
        self.tag_size_combo.setStyleSheet("QComboBox { padding: 2px 8px; font-size: 11px; min-height: 22px; }")
        self.tag_size_combo.addItem("Small (10px)", "small")
        self.tag_size_combo.addItem("Default (11px)", "default")
        self.tag_size_combo.addItem("Large (13px)", "large")
        self.tag_size_combo.addItem("Extra Large (15px)", "xlarge")

        saved_tag_size = self.config.get("tag_chip_size", "default")
        idx = self.tag_size_combo.findData(saved_tag_size)
        if idx >= 0:
            self.tag_size_combo.setCurrentIndex(idx)
        else:
            self.tag_size_combo.setCurrentIndex(1)

        TagChip.current_size = saved_tag_size
        self.tag_size_combo.currentIndexChanged.connect(self._on_tag_size_changed)
        header_top_row.addWidget(self.tag_size_combo)

        header_top_row.addSpacing(6)

        self.layout_toggle_btn = QPushButton(
            "⬍ Top/Bottom View" if initial_orient == Qt.Orientation.Horizontal else "⬄ Side-by-Side View"
        )
        self.layout_toggle_btn.setFixedHeight(26)
        self.layout_toggle_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                border-color: #58a6ff;
                background-color: #30363d;
            }
        """)
        self.layout_toggle_btn.clicked.connect(self._toggle_editor_layout)
        header_top_row.addWidget(self.layout_toggle_btn)

        tag_edit_layout.addLayout(header_top_row)

        # Row 2: Legend Bar (Clean pill bar, proper spacing, no overlapping)
        legend_frame = QFrame()
        legend_frame.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
                padding: 3px 8px;
            }
        """)
        legend_layout = QHBoxLayout(legend_frame)
        legend_layout.setContentsMargins(6, 2, 6, 2)
        legend_layout.setSpacing(12)

        legend_label = QLabel(
            "<span style='color:#58a6ff;'>● Existing / Match</span> &nbsp;&nbsp; "
            "<span style='color:#3fb950;'>● Approved (New)</span> &nbsp;&nbsp; "
            "<span style='color:#bc8cff;'>● Translated</span> &nbsp;&nbsp; "
            "<span style='color:#f85149;'>◆ Advanced</span> &nbsp;&nbsp; "
            "<span style='color:#f0883e;'>● Pending</span> &nbsp;&nbsp; "
            "<span style='color:#8b949e; text-decoration:line-through;'>● Skipped</span>"
        )
        legend_label.setStyleSheet("font-size: 11px; background: transparent;")
        legend_layout.addWidget(legend_label)
        legend_layout.addStretch()

        tag_edit_layout.addWidget(legend_frame)

        # Row 3: Rating / Caption Banner Card (Clean card with padding, only visible when ratings/caption exist)
        self.rating_card = QFrame()
        self.rating_card.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
            }
        """)
        rating_card_layout = QVBoxLayout(self.rating_card)
        rating_card_layout.setContentsMargins(10, 5, 10, 5)
        rating_card_layout.setSpacing(4)

        self.rating_label = QLabel("")
        self.rating_label.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        self.rating_label.setWordWrap(True)
        rating_card_layout.addWidget(self.rating_label)

        self.clip_chips_widget = QWidget()
        self.clip_chips_widget.setStyleSheet("background: transparent;")
        self.clip_chips_layout = FlowLayout(self.clip_chips_widget, spacing=6)
        self.clip_chips_layout.setContentsMargins(0, 0, 0, 0)
        self.clip_chips_widget.setVisible(False)
        rating_card_layout.addWidget(self.clip_chips_widget)

        self.rating_card.setVisible(False)
        tag_edit_layout.addWidget(self.rating_card)

        # Row 3b: Manual Tag Input Bar (Autocomplete + Tab/Enter to cement)
        manual_bar = QFrame()
        manual_bar.setStyleSheet("""
            QFrame {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 6px;
            }
        """)
        manual_layout = QHBoxLayout(manual_bar)
        manual_layout.setContentsMargins(10, 4, 10, 4)
        manual_layout.setSpacing(8)

        manual_lbl = QLabel("➕ Add Tag:")
        manual_lbl.setStyleSheet("color: #3fb950; font-size: 11px; font-weight: 600; border: none; background: transparent;")
        manual_layout.addWidget(manual_lbl)

        self.manual_tag_input = TagInputLineEdit()
        self.manual_tag_input.setPlaceholderText("Type tag (autocompletes from library or enter custom), press Tab / Enter to add...")
        self.manual_tag_input.setEnabled(False)
        self.manual_tag_input.setStyleSheet("""
            QLineEdit {
                background-color: #0d1117;
                color: #e6edf3;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 3px 8px;
                font-size: 11px;
            }
            QLineEdit:focus { border-color: #3fb950; }
            QLineEdit:disabled { color: #484f58; border-color: #21262d; }
        """)
        self.manual_tag_completer_model = QStringListModel(self)
        self.manual_tag_completer = QCompleter(self.manual_tag_completer_model, self)
        self.manual_tag_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.manual_tag_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.manual_tag_completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self.manual_tag_completer.popup().setStyleSheet("""
            QListView {
                background-color: #161b22;
                color: #e6edf3;
                border: 1px solid #30363d;
                selection-background-color: #1f6feb;
                selection-color: #ffffff;
                font-size: 11px;
                padding: 2px;
            }
        """)
        self.manual_tag_input.setCompleter(self.manual_tag_completer)
        self.manual_tag_input.tag_submitted.connect(self._add_manual_tag)
        manual_layout.addWidget(self.manual_tag_input, stretch=1)

        self.add_manual_tag_btn = QPushButton("+ Add")
        self.add_manual_tag_btn.setFixedHeight(24)
        self.add_manual_tag_btn.setEnabled(False)
        self.add_manual_tag_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #3fb950;
                border: 1px solid #2ea043;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: rgba(46, 160, 67, 0.16); border-color: #3fb950; }
            QPushButton:disabled { background-color: transparent; color: #484f58; border-color: #21262d; }
        """)
        self.add_manual_tag_btn.clicked.connect(self.manual_tag_input._submit)
        manual_layout.addWidget(self.add_manual_tag_btn)

        self._refresh_manual_tag_completer()
        tag_edit_layout.addWidget(manual_bar)

        # Row 4: Tags Container (Scrollable)
        tags_scroll = QScrollArea()
        tags_scroll.setObjectName("detectedTagsCard")
        tags_scroll.setWidgetResizable(True)
        tags_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tags_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tags_scroll.setStyleSheet("""
            #detectedTagsCard {
                background-color: #161b22;
                border: 1px solid #21262d;
                border-radius: 8px;
            }
        """)
        tags_scroll.viewport().setStyleSheet("background: transparent;")

        self.tags_container = QWidget()
        self.tags_container.setStyleSheet("background: transparent;")
        self.tags_vlayout = QVBoxLayout(self.tags_container)
        self.tags_vlayout.setContentsMargins(10, 8, 10, 8)
        self.tags_vlayout.setSpacing(8)

        tags_scroll.setWidget(self.tags_container)

        # ── Existing Tags Card (Interactive Chips - Resizable) ─────────
        self.existing_tags_card = QFrame()
        self.existing_tags_card.setObjectName("existingTagsCard")
        self.existing_tags_card.setMinimumHeight(65)
        self.existing_tags_card.setStyleSheet("""
            #existingTagsCard {
                background-color: #161b22;
                border: 1px solid #30363d;
                border-radius: 8px;
            }
        """)
        ex_vlayout = QVBoxLayout(self.existing_tags_card)
        ex_vlayout.setContentsMargins(10, 8, 10, 8)
        ex_vlayout.setSpacing(6)

        # Header with title, count, and action buttons
        ex_header = QHBoxLayout()
        ex_header.setSpacing(8)

        ex_title = QLabel("<b>📁 Existing Image Tags</b>")
        ex_title.setStyleSheet("color: #38bdf8; font-size: 12px; background: transparent;")
        ex_header.addWidget(ex_title)

        self.existing_count_lbl = QLabel("")
        self.existing_count_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        ex_header.addWidget(self.existing_count_lbl)

        ex_header.addStretch()

        self.clear_existing_btn = QPushButton("✕ Clear All")
        self.clear_existing_btn.setToolTip("Grey out all existing tags (will be removed when writing to image)")
        self.clear_existing_btn.setFixedHeight(24)
        self.clear_existing_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #f85149;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(218, 54, 51, 0.13);
                border-color: #f85149;
            }
            QPushButton:disabled {
                color: #484f58;
                border-color: #21262d;
                background-color: transparent;
            }
        """)
        self.clear_existing_btn.clicked.connect(self._clear_all_existing_tags)
        ex_header.addWidget(self.clear_existing_btn)

        self.clear_nonmatching_btn = QPushButton("✕ Clear Non-Matching")
        self.clear_nonmatching_btn.setToolTip("Grey out existing tags that are not in the newly detected tags (will be removed when writing)")
        self.clear_nonmatching_btn.setFixedHeight(24)
        self.clear_nonmatching_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #2dd4bf;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(45, 212, 191, 0.14);
                border-color: #2dd4bf;
            }
            QPushButton:disabled {
                color: #484f58;
                border-color: #21262d;
                background-color: transparent;
            }
        """)
        self.clear_nonmatching_btn.clicked.connect(self._clear_non_matching_existing_tags)
        ex_header.addWidget(self.clear_nonmatching_btn)

        self.restore_existing_btn = QPushButton("↺ Restore All")
        self.restore_existing_btn.setToolTip("Restore all greyed-out existing tags")
        self.restore_existing_btn.setFixedHeight(24)
        self.restore_existing_btn.setStyleSheet("""
            QPushButton {
                background-color: #21262d;
                color: #58a6ff;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: rgba(31, 111, 235, 0.13);
                border-color: #58a6ff;
            }
            QPushButton:disabled {
                color: #484f58;
                border-color: #21262d;
                background-color: transparent;
            }
        """)
        self.restore_existing_btn.clicked.connect(self._restore_all_existing_tags)
        ex_header.addWidget(self.restore_existing_btn)

        ex_vlayout.addLayout(ex_header)

        # Scrollable flow area for existing tag chips
        self.existing_scroll = QScrollArea()
        self.existing_scroll.setWidgetResizable(True)
        self.existing_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.existing_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.existing_scroll.setMinimumHeight(32)
        self.existing_scroll.setStyleSheet("background: transparent; border: none;")

        self.existing_chips_container = FlowContainer(margin=2, spacing=4)
        self.existing_chips_container.setStyleSheet("background: transparent;")
        self.existing_flow = self.existing_chips_container.flow

        self.existing_scroll.setWidget(self.existing_chips_container)
        ex_vlayout.addWidget(self.existing_scroll)

        # Vertical Splitter between Detected Tags scroll area and Existing Tags card
        self.tags_existing_splitter = QSplitter(Qt.Orientation.Vertical)
        self.tags_existing_splitter.setChildrenCollapsible(False)
        self.tags_existing_splitter.addWidget(tags_scroll)
        self.tags_existing_splitter.addWidget(self.existing_tags_card)
        self.tags_existing_splitter.setStretchFactor(0, 4)
        self.tags_existing_splitter.setStretchFactor(1, 1)
        self.tags_existing_splitter.setSizes([450, 110])

        tag_edit_layout.addWidget(self.tags_existing_splitter, stretch=1)

        self.editor_splitter.addWidget(self.tag_editor_container)

        if initial_orient == Qt.Orientation.Horizontal:
            self.editor_splitter.setSizes([450, 550])
        else:
            self.editor_splitter.setSizes([280, 420])

        right_layout.addWidget(self.editor_splitter)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)

        ws_layout.addWidget(splitter)
        self.content_stack.addWidget(self.workspace_widget)

        # PAGE 1: Library Manager (5-Column)
        self.library_manager = LibraryManagerWidget(self.tag_library)
        self.library_manager.set_advanced_visible(self.advanced_tags_enabled)
        self.library_manager.library_updated.connect(self._on_library_modified)
        self.content_stack.addWidget(self.library_manager)

        main_layout.addWidget(self.content_stack)

        # ── 3. Footer Progress & Status ──────────────────────────────────
        footer = QHBoxLayout()
        footer.setContentsMargins(12, 6, 12, 6)
        footer.setSpacing(8)
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #8b949e; font-size: 12px; background: transparent; padding: 2px 4px;")
        footer.addWidget(self.status_label)

        footer.addStretch()

        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setVisible(False)
        footer.addWidget(self.progress_bar)

        footer.addSpacing(6)

        # Load / Drop Toggles (bottom status bar)
        self.always_replace_chk = QCheckBox("Always Replace")
        self.always_replace_chk.setChecked(self.always_replace_on_drop)
        self.always_replace_chk.setStyleSheet("font-size: 11px;")
        self.always_replace_chk.setToolTip(
            "When dropping images onto an existing list, automatically replace\n"
            "the list without asking whether to replace or append."
        )
        self.always_replace_chk.toggled.connect(self._on_always_replace_toggled)
        footer.addWidget(self.always_replace_chk)

        self.analyze_on_load_chk = QCheckBox("Analyze on Load")
        self.analyze_on_load_chk.setChecked(self.analyze_on_load)
        self.analyze_on_load_chk.setStyleSheet("font-size: 11px;")
        self.analyze_on_load_chk.setToolTip(
            "Automatically run AI tag analysis immediately after images\n"
            "are dropped or loaded from a folder."
        )
        self.analyze_on_load_chk.toggled.connect(self._on_analyze_on_load_toggled)
        footer.addWidget(self.analyze_on_load_chk)

        footer.addSpacing(6)

        # Model Selector Dropdown (bottom status bar)
        model_lbl = QLabel("Model:")
        model_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        footer.addWidget(model_lbl)

        self.model_combo = QComboBox()
        self.model_combo.setFixedHeight(24)
        self.model_combo.setStyleSheet("QComboBox { padding: 2px 8px; font-size: 11px; min-height: 20px; }")
        for k, v in AVAILABLE_MODELS.items():
            self.model_combo.addItem(v["name"], k)
        current_idx = self.model_combo.findData(self.engine.model_key)
        if current_idx >= 0:
            self.model_combo.setCurrentIndex(current_idx)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        footer.addWidget(self.model_combo)

        self.run_clip_chk = QCheckBox("Run CLIP")
        self.run_clip_chk.setChecked(self.custom_attributes.get("enabled", True))
        self.run_clip_chk.setStyleSheet("font-size: 11px;")
        self.run_clip_chk.setToolTip("Enable or disable the CLIP custom attribute pass during analysis")
        self.run_clip_chk.toggled.connect(self._on_run_clip_toggled)
        footer.addWidget(self.run_clip_chk)

        footer.addSpacing(4)

        # Confidence Threshold Slider (bottom status bar)
        conf_lbl = QLabel("Confidence:")
        conf_lbl.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        footer.addWidget(conf_lbl)

        self.threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.threshold_slider.setRange(10, 80)
        self.threshold_slider.setValue(int(self.engine.general_threshold * 100))
        self.threshold_slider.setFixedWidth(100)
        self.threshold_slider.valueChanged.connect(self._on_threshold_changed)
        footer.addWidget(self.threshold_slider)

        self.threshold_label = QLabel(f"{self.engine.general_threshold:.2f}")
        self.threshold_label.setStyleSheet("""
            QLabel {
                background-color: #21262d;
                color: #58a6ff;
                border: 1px solid #30363d;
                border-radius: 4px;
                padding: 2px 6px;
                font-family: Consolas, monospace;
                font-weight: bold;
                font-size: 11px;
            }
        """)
        self.threshold_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.threshold_label.setFixedWidth(42)
        footer.addWidget(self.threshold_label)

        footer.addSpacing(6)

        # ExifTool Status Button / Badge (bottom right)
        self.exif_btn = QPushButton("ExifTool...")
        self.exif_btn.setFixedHeight(24)
        self.exif_btn.clicked.connect(lambda: self._setup_exiftool(then_write=False))
        footer.addWidget(self.exif_btn)

        footer.addSpacing(4)

        # Device Badge (bottom right)
        self.device_badge = QLabel("Detecting...")
        self.device_badge.setFixedHeight(24)
        self.device_badge.setStyleSheet("""
            background-color: #21262d;
            color: #8b949e;
            border: 1px solid #30363d;
            border-radius: 6px;
            padding: 3px 10px;
            font-weight: 600;
            font-size: 11px;
        """)
        footer.addWidget(self.device_badge)
        self._update_exif_badge()

        # Build / Version Badge (bottom right)
        build_badge = QLabel(APP_BUILD_STRING)
        build_badge.setFixedHeight(24)
        build_badge.setStyleSheet("""
            QLabel {
                background-color: #21262d;
                color: #8b949e;
                border: 1px solid #30363d;
                border-radius: 6px;
                padding: 2px 8px;
                font-family: Consolas, monospace;
                font-size: 11px;
                font-weight: 600;
            }
        """)
        build_badge.setToolTip(f"Auto Photo Tagger {APP_BUILD_STRING}")
        footer.addWidget(build_badge)

        main_layout.addLayout(footer)

    # ── Background Initialization ────────────────────────────────────────────

    def _init_engine_background(self):
        """Load engine without blocking UI."""
        class InitWorker(QThread):
            loaded = pyqtSignal(str)
            failed = pyqtSignal(str)

            def __init__(self, engine):
                super().__init__()
                self.engine = engine

            def run(self):
                try:
                    self.engine.load_model()
                    self.loaded.emit(self.engine.provider_info)
                except Exception as e:
                    self.failed.emit(str(e))

        self.init_thread = InitWorker(self.engine)
        self.init_thread.loaded.connect(self._on_engine_loaded)
        self.init_thread.failed.connect(lambda err: self.device_badge.setText(f"Error: {err}"))
        self.init_thread.start()

    def _on_engine_loaded(self, provider):
        is_gpu = "cpu" not in provider.lower()
        if is_gpu:
            icon = "⚡"
            self.device_badge.setStyleSheet("""
                background-color: rgba(35, 134, 54, 0.13);
                color: #3fb950;
                border: 1px solid #2ea043;
                border-radius: 6px;
                padding: 3px 10px;
                font-weight: 600;
                font-size: 11px;
            """)
        else:
            icon = "💻"
            self.device_badge.setStyleSheet("""
                background-color: rgba(56, 139, 253, 0.1);
                color: #58a6ff;
                border: 1px solid #388bfd;
                border-radius: 6px;
                padding: 3px 10px;
                font-weight: 600;
                font-size: 11px;
            """)
        self.device_badge.setText(f"{icon} {provider}")
        self.device_badge.setToolTip(f"Active Inference Provider: {provider}")
        exif_status = "ExifTool ✓" if self.metadata_handler else "ExifTool ✕"
        self.status_label.setText(f"Ready — {provider} | {exif_status}")
        self.setWindowTitle(f"Auto Photo Tagger {APP_BUILD_STRING} — {provider}")
        self._update_exif_badge()

    def _update_exif_badge(self):
        """Update ExifTool status badge in footer status bar."""
        if self.metadata_handler:
            self.exif_btn.setText("ExifTool ✓")
            self.exif_btn.setStyleSheet("""
                QPushButton {
                    background-color: rgba(35, 134, 54, 0.13);
                    color: #3fb950;
                    border: 1px solid #2ea043;
                    border-radius: 6px;
                    padding: 3px 10px;
                    font-weight: 600;
                    font-size: 11px;
                }
                QPushButton:hover { background-color: rgba(35, 134, 54, 0.27); }
            """)
            self.exif_btn.setToolTip(f"ExifTool active: {self.metadata_handler.exiftool_path}\nClick to change location or update.")
        else:
            self.exif_btn.setText("ExifTool ✕")
            self.exif_btn.setStyleSheet("""
                QPushButton {
                    background-color: rgba(210, 153, 34, 0.13);
                    color: #f0883e;
                    border: 1px solid #d29922;
                    border-radius: 6px;
                    padding: 3px 10px;
                    font-weight: 600;
                    font-size: 11px;
                }
                QPushButton:hover { background-color: rgba(210, 153, 34, 0.27); }
            """)
            self.exif_btn.setToolTip("ExifTool not detected. Click to locate existing or download.")

    def _setup_exiftool(self, then_write: bool = False) -> bool:
        """Prompt to locate or download ExifTool."""
        dialog = ExifToolSetupDialog(self, current_path=self.config.get("exiftool_path"))
        if dialog.exec() and dialog.configured_path:
            path = dialog.configured_path
            self.config["exiftool_path"] = path
            self._save_config()
            try:
                if self.metadata_handler:
                    self.metadata_handler.close()
                self.metadata_handler = MetadataHandler(exiftool_path=path)
                self._update_exif_badge()
                self.status_label.setText(f"ExifTool configured: {path} ✓")

                # If images loaded and haven't read existing tags yet, read them now
                if self.image_paths and not self.existing_tags:
                    def on_meta(meta):
                        self.existing_tags = meta
                        self._update_existing_tags_display()

                    self.meta_reader = MetaReadWorker(self.metadata_handler, self.image_paths)
                    self.meta_reader.finished.connect(on_meta)
                    self.meta_reader.start()

                if then_write:
                    self._start_batch_write()
                return True
            except Exception as e:
                QMessageBox.critical(self, "ExifTool Error", f"Failed to initialize ExifTool:\n\n{e}")
                self._update_exif_badge()
                return False
        return False

    # ── View & Model Controls ────────────────────────────────────────────────

    def _toggle_view(self):
        if self.content_stack.currentIndex() == 0:
            self.content_stack.setCurrentIndex(1)
            self.view_btn.setText("🏷️ Tagger Workspace")
            self.library_manager.refresh()
        else:
            self.content_stack.setCurrentIndex(0)
            self.view_btn.setText("📚 Tag Libraries")

    def _on_model_changed(self):
        new_key = self.model_combo.currentData()
        if not new_key or new_key == self.engine.model_key:
            return

        cfg = AVAILABLE_MODELS.get(new_key)
        if not cfg:
            return

        # Check if the model is installed on disk
        if not self.engine.is_model_installed(new_key):
            file_size_str = "~380 MB"
            reply = QMessageBox.question(
                self,
                "Model Not Installed",
                f"The model '{cfg['name']}' is not currently downloaded.\n\n"
                f"Would you like to download and install this model now?\n"
                f"(File size: {file_size_str} from HuggingFace)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )

            if reply != QMessageBox.StandardButton.Yes:
                # User cancelled -> revert combo box selection back to active model
                self.model_combo.blockSignals(True)
                prev_idx = self.model_combo.findData(self.engine.model_key)
                if prev_idx >= 0:
                    self.model_combo.setCurrentIndex(prev_idx)
                self.model_combo.blockSignals(False)
                self.status_label.setText(f"Model switch cancelled. Keeping {AVAILABLE_MODELS[self.engine.model_key]['name']}.")
                return

        # User confirmed or model already exists -> proceed with switch
        prev_key = self.engine.model_key
        self.model_combo.setEnabled(False)
        self.analyze_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # indeterminate busy mode
        self.status_label.setText(f"Loading {cfg['name']}...")

        class SwitchWorker(QThread):
            progress = pyqtSignal(str)
            done = pyqtSignal()
            failed = pyqtSignal(str)

            def __init__(self, engine, key):
                super().__init__()
                self.engine = engine
                self.key = key

            def run(self):
                try:
                    def cb(msg):
                        self.progress.emit(msg)
                    self.engine.switch_model(self.key, progress_callback=cb)
                    self.done.emit()
                except Exception as e:
                    self.failed.emit(str(e))

        self.switch_worker = SwitchWorker(self.engine, new_key)
        self.switch_worker.progress.connect(lambda msg: self.status_label.setText(msg))

        def on_done():
            self.model_combo.setEnabled(True)
            self.analyze_btn.setEnabled(len(self.image_paths) > 0)
            self.progress_bar.setVisible(False)
            self.status_label.setText(f"Active model: {AVAILABLE_MODELS[new_key]['name']} ✓")
            self.config["model"] = new_key
            self._save_config()

        def on_failed(err):
            self.model_combo.setEnabled(True)
            self.analyze_btn.setEnabled(len(self.image_paths) > 0)
            self.progress_bar.setVisible(False)
            # Revert combo box to previous working model
            self.model_combo.blockSignals(True)
            prev_idx = self.model_combo.findData(prev_key)
            if prev_idx >= 0:
                self.model_combo.setCurrentIndex(prev_idx)
            self.model_combo.blockSignals(False)
            self.status_label.setText(f"Failed to switch model: {err}")
            QMessageBox.critical(self, "Model Installation Error", f"Failed to download or load model '{cfg['name']}':\n\n{err}")

        self.switch_worker.done.connect(on_done)
        self.switch_worker.failed.connect(on_failed)
        self.switch_worker.start()

    def _on_threshold_changed(self, val):
        flt = val / 100.0
        self.engine.general_threshold = flt
        self.threshold_label.setText(f"{flt:.2f}")
        self.config["threshold"] = flt
        self._save_config()

    def _on_tag_size_changed(self):
        new_size = self.tag_size_combo.currentData() or "default"
        TagChip.current_size = new_size
        self.config["tag_chip_size"] = new_size
        self._save_config()
        self._refresh_manual_tag_completer()
        if self.selected_path:
            self._update_existing_tags_display()
            self._refresh_tag_display(self.selected_path)
            self._update_existing_tags_display()

    # ── Drag & Drop Event Handlers ───────────────────────────────────────────

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self._handle_dropped_paths(paths)
            event.acceptProposedAction()

    def _on_always_replace_toggled(self, checked: bool):
        self.always_replace_on_drop = checked
        self.config["always_replace_on_drop"] = checked
        self._save_config()

    def _on_analyze_on_load_toggled(self, checked: bool):
        self.analyze_on_load = checked
        self.config["analyze_on_load"] = checked
        self._save_config()

    def _on_run_clip_toggled(self, checked: bool):
        self.custom_attributes["enabled"] = checked
        save_custom_attributes(self.custom_attributes)
        if hasattr(self, "library_manager") and hasattr(self.library_manager, "attr_enabled_chk"):
            self.library_manager.attr_enabled_chk.blockSignals(True)
            self.library_manager.attr_enabled_chk.setChecked(checked)
            self.library_manager.attr_enabled_chk.blockSignals(False)
            self.library_manager.custom_attrs_data["enabled"] = checked
        self.status_label.setText(f"CLIP custom attributes {'enabled' if checked else 'disabled'}")

    def _handle_dropped_paths(self, paths: list):
        """Process dropped image files or folders."""
        extracted = extract_images_from_paths(paths)
        if not extracted:
            QMessageBox.information(
                self, "No Images Found",
                "No supported images (.jpg, .png, .webp, .bmp, .tif, .gif) found in the dropped items."
            )
            return

        if not self.image_paths or getattr(self, "always_replace_on_drop", False):
            self._load_image_paths(extracted, source_label=f"{len(extracted)} dropped images")
        else:
            # Prompt user to replace or append
            msg = QMessageBox(self)
            msg.setWindowTitle("Load Dropped Images")
            msg.setText(f"You dropped {len(extracted)} image(s).\nHow would you like to load them?")
            replace_btn = msg.addButton("Replace Current List", QMessageBox.ButtonRole.AcceptRole)
            append_btn = msg.addButton("Add to Existing List", QMessageBox.ButtonRole.ActionRole)
            cancel_btn = msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
            msg.setDefaultButton(replace_btn)
            msg.exec()

            if msg.clickedButton() == replace_btn:
                self._load_image_paths(extracted, source_label=f"{len(extracted)} dropped images")
            elif msg.clickedButton() == append_btn:
                self._append_image_paths(extracted)

    # ── Folder & Image Loading ───────────────────────────────────────────────

    def _select_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Image Folder")
        if folder:
            images = find_images_in_folder(folder)
            if not images:
                QMessageBox.information(self, "No Images", "No supported image files found in folder.")
                return
            self._load_image_paths(images, source_label=Path(folder).name)

    def _load_folder(self, folder_path: str):
        images = find_images_in_folder(folder_path)
        if not images:
            QMessageBox.information(self, "No Images", "No supported image files found in folder.")
            return
        self._load_image_paths(images, source_label=Path(folder_path).name)

    def _load_image_paths(self, image_paths: list, source_label: str = "Folder"):
        self.image_paths = list(image_paths)
        self.image_list.clear()
        self.results.clear()
        self.processed_tags.clear()
        self.edited_tags.clear()
        self.manual_tags.clear()
        self.skipped_tags.clear()
        self.existing_tags.clear()
        self.thumbnail_cache.clear()
        self.selected_path = None

        count = len(self.image_paths)
        self.image_count_label.setText(f"{count} images")
        self.status_label.setText(f"Loaded {count} images from {source_label}. Ready to Analyze.")
        self.analyze_btn.setEnabled(True)
        self.write_btn.setEnabled(False)

        # Batch-read existing metadata tags in background
        if self.metadata_handler:
            def on_meta(meta):
                self.existing_tags = meta
                for i in range(self.image_list.count()):
                    item = self.image_list.item(i)
                    p = item.data(Qt.ItemDataRole.UserRole)
                    self._update_image_list_item(item, p)
                self._update_existing_tags_display()
                if self.selected_path:
                    self._refresh_tag_display(self.selected_path)
                self._check_write_button_state()

            self.meta_reader = MetaReadWorker(self.metadata_handler, self.image_paths)
            self.meta_reader.finished.connect(on_meta)
            self.meta_reader.start()

        # Add items to virtualized list and launch async thumbnail rendering
        size = self.thumb_size_combo.currentData() or 0
        self.image_list.setIconSize(QSize(size, size) if size > 0 else QSize(0, 0))

        for p in self.image_paths:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setCheckState(Qt.CheckState.Checked)
            self._update_image_list_item(item, p)
            self.image_list.addItem(item)

            thumb_task = ThumbnailRunnable(p, size=128)
            thumb_task.signals.loaded.connect(self._on_thumbnail_ready)
            self.thread_pool.start(thumb_task)

        if hasattr(self, "filter_all_btn"):
            self.filter_all_btn.setChecked(True)
        if hasattr(self, "filter_pending_btn"):
            self.filter_pending_btn.setChecked(False)
            self.filter_pending_btn.setText("⚠️ Pending")
            self.filter_pending_btn.setEnabled(True)
        if hasattr(self, "filter_unmatched_btn"):
            self.filter_unmatched_btn.setChecked(False)
            self.filter_unmatched_btn.setEnabled(True)
        if hasattr(self, "filter_existing_btn"):
            self.filter_existing_btn.setChecked(False)
            self.filter_existing_btn.setEnabled(True)

        if self.image_paths:
            self.image_list.setCurrentRow(0)
            self._select_image(self.image_paths[0])
            if getattr(self, "analyze_on_load", False) and not self.is_processing:
                self._run_analysis_on_paths(list(self.image_paths))

    def _append_image_paths(self, new_paths: list):
        """Append new image paths to the existing list."""
        existing_set = set(self.image_paths)
        to_add = [p for p in new_paths if p not in existing_set]
        if not to_add:
            QMessageBox.information(self, "No New Images", "All dropped images are already in the list.")
            return

        self.image_paths.extend(to_add)
        count = len(self.image_paths)
        self.image_count_label.setText(f"{count} images")
        self.status_label.setText(f"Added {len(to_add)} images (total {count}).")
        self.analyze_btn.setEnabled(True)

        for p in to_add:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setCheckState(Qt.CheckState.Checked)
            self._update_image_list_item(item, p)
            self.image_list.addItem(item)

            thumb_task = ThumbnailRunnable(p, size=128)
            thumb_task.signals.loaded.connect(self._on_thumbnail_ready)
            self.thread_pool.start(thumb_task)

        if hasattr(self, "filter_pending_btn"):
            self.filter_pending_btn.setEnabled(True)

        if self.metadata_handler:
            def on_meta_add(meta):
                self.existing_tags.update(meta)
                self._update_existing_tags_display()
                if self.selected_path:
                    self._refresh_tag_display(self.selected_path)
                self._check_write_button_state()

            self.meta_add_reader = MetaReadWorker(self.metadata_handler, to_add)
            self.meta_add_reader.finished.connect(on_meta_add)
            self.meta_add_reader.start()

        if self.selected_path is None and self.image_paths:
            self.image_list.setCurrentRow(0)
            self._select_image(self.image_paths[0])

        if getattr(self, "analyze_on_load", False) and not self.is_processing and to_add:
            self._run_analysis_on_paths(list(to_add))

    def _clear_images(self):
        """Clear all loaded images and reset tag views."""
        self.image_paths.clear()
        self.image_list.clear()
        self.results.clear()
        self.processed_tags.clear()
        self.edited_tags.clear()
        self.manual_tags.clear()
        self.skipped_tags.clear()
        self.existing_tags.clear()
        self.thumbnail_cache.clear()
        self.selected_path = None
        self.preview_widget.set_image(None)
        self.image_count_label.setText("No images loaded")
        self.status_label.setText("Ready")
        self.analyze_btn.setEnabled(False)
        self.quick_analyze_btn.setEnabled(False)
        self.quick_write_btn.setEnabled(False)
        if hasattr(self, "manual_tag_input"):
            self.manual_tag_input.setEnabled(False)
            self.add_manual_tag_btn.setEnabled(False)
        self.write_btn.setEnabled(False)
        self.rating_label.setText("")
        self._clear_clip_chips()
        self.rating_card.setVisible(False)
        self._update_existing_tags_display()

        if hasattr(self, "filter_all_btn"):
            self.filter_all_btn.setChecked(True)
        if hasattr(self, "filter_pending_btn"):
            self.filter_pending_btn.setChecked(False)
            self.filter_pending_btn.setText("⚠️ Pending")
            self.filter_pending_btn.setEnabled(False)
        if hasattr(self, "filter_unmatched_btn"):
            self.filter_unmatched_btn.setChecked(False)
            self.filter_unmatched_btn.setEnabled(False)
        if hasattr(self, "filter_existing_btn"):
            self.filter_existing_btn.setChecked(False)
            self.filter_existing_btn.setEnabled(False)

        while self.tags_vlayout.count():
            item = self.tags_vlayout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

    # ── View Settings & Orientation ──────────────────────────────────────────

    def _apply_thumbnail_settings(self):
        """Change thumbnail icon size (0 = None / hidden)."""
        size = self.thumb_size_combo.currentData() or 0
        show = size > 0
        self.image_list.setIconSize(QSize(size, size) if show else QSize(0, 0))

        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            p = item.data(Qt.ItemDataRole.UserRole)
            if show and p in self.thumbnail_cache:
                scaled = self.thumbnail_cache[p].scaled(
                    QSize(size, size),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                item.setIcon(QIcon(scaled))
            else:
                item.setIcon(QIcon())
            self._update_image_list_item(item, p)

        self.config["show_thumbnails"] = show
        if show:
            self.config["thumbnail_size"] = size
        self._save_config()

    def _toggle_editor_layout(self):
        """Toggle preview layout between Top/Bottom and Side-by-Side."""
        if self.editor_splitter.orientation() == Qt.Orientation.Vertical:
            self.editor_splitter.setOrientation(Qt.Orientation.Horizontal)
            self.layout_toggle_btn.setText("⬍ Top/Bottom View")
            self.config["preview_orientation"] = "horizontal"
            w = max(self.editor_splitter.width(), 600)
            self.editor_splitter.setSizes([int(w * 0.45), int(w * 0.55)])
        else:
            self.editor_splitter.setOrientation(Qt.Orientation.Vertical)
            self.layout_toggle_btn.setText("⬄ Side-by-Side View")
            self.config["preview_orientation"] = "vertical"
            h = max(self.editor_splitter.height(), 500)
            self.editor_splitter.setSizes([int(h * 0.38), int(h * 0.62)])
        self._save_config()
        self.preview_widget._update_scaled_pixmap()

    def _on_thumbnail_ready(self, path: str, pixmap: QPixmap):
        self.thumbnail_cache[path] = pixmap
        size = self.thumb_size_combo.currentData() or 0
        if size <= 0:
            return
        scaled = pixmap.scaled(
            QSize(size, size),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == path:
                item.setIcon(QIcon(scaled))
                break

    def _get_existing_mismatch_context(self, path: str) -> tuple:
        """Return (adv_enabled, has_analysis, detected_final_set) for evaluating existing tags on path."""
        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        processed = self.processed_tags.get(path)
        has_analysis = (
            processed is not None
            and "error" not in self.results.get(path, {})
        )
        detected_final = set()
        if has_analysis:
            detected_final = {
                normalize_tag(d)
                for d in processed.get("final_tags", [])
                if adv_enabled or not self.tag_library.is_advanced(d)
            }
        return adv_enabled, has_analysis, detected_final

    def _get_existing_tag_mismatch_reason(self, path: str, tag: str, context: tuple = None) -> str:
        """Return a reason string if an existing tag is not in the newly detected tags (requires analysis)."""
        adv_enabled, has_analysis, detected_final = context or self._get_existing_mismatch_context(path)
        if not has_analysis:
            return ""

        norm = normalize_tag(tag)
        if norm in detected_final:
            return ""

        status, final_tag, _ = self.tag_library.get_status(tag)
        if status == "blocked":
            return "Not in detected tags (blocked in library)"
        if not adv_enabled and (self.tag_library.is_advanced(tag) or self.tag_library.is_advanced(final_tag)):
            return "Not in detected tags (Advanced mode is OFF)"
        if status == "approved" and normalize_tag(final_tag) != norm:
            return f"Not in detected tags (alias → '{format_tag(final_tag)}')"
        if status == "pending":
            return "Not in detected tags (not in library)"
        return "Not in detected tags"

    def _count_non_matching_existing_tags(self, path: str, include_skipped: bool = False) -> int:
        """Count existing tags on path that are not in newly detected tags."""
        existing = self._get_existing_tags(path)
        if not existing:
            return 0
        skipped = set() if include_skipped else self.skipped_tags.get(path, set())
        ctx = self._get_existing_mismatch_context(path)
        return sum(
            1 for t in existing
            if normalize_tag(t) not in skipped and self._get_existing_tag_mismatch_reason(path, t, ctx)
        )

    def _refresh_list_item_for_path(self, path: str):
        """Refresh the QListWidgetItem matching path."""
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == path:
                self._update_image_list_item(item, path)
                break

    def _update_image_list_item(self, item: QListWidgetItem, path: str):
        """Update a list item's color-coded badges, filename color, and tooltip."""
        fname = Path(path).name
        proc = self.processed_tags.get(path)
        existing_n = len(self._get_existing_tags(path))
        active_mismatch_n = self._count_non_matching_existing_tags(path, include_skipped=False)
        total_mismatch_n = self._count_non_matching_existing_tags(path, include_skipped=True)
        thumbs_on = (self.thumb_size_combo.currentData() or 0) > 0 if hasattr(self, "thumb_size_combo") else True

        show_pend = not hasattr(self, "show_flag_pending_chk") or self.show_flag_pending_chk.isChecked()
        show_adv = not hasattr(self, "show_flag_adv_chk") or self.show_flag_adv_chk.isChecked()
        show_unmatched = not hasattr(self, "show_flag_unmatched_chk") or self.show_flag_unmatched_chk.isChecked()
        show_existing = not hasattr(self, "show_flag_existing_chk") or self.show_flag_existing_chk.isChecked()
        show_detected = not hasattr(self, "show_flag_detected_chk") or self.show_flag_detected_chk.isChecked()

        badges = []
        tips = [fname]

        if proc:
            adv_enabled = getattr(self, "advanced_tags_enabled", True)
            raw_approved = proc.get("approved", [])
            raw_pending = proc.get("pending", [])
            raw_adv = proc.get("advanced", [])

            if adv_enabled:
                app_n = len(raw_approved)
                pend_n = len(raw_pending)
                adv_n = len(raw_adv)
            else:
                app_n = sum(1 for t, _ in raw_approved if not self.tag_library.is_advanced(t))
                pend_n = sum(1 for t in raw_pending if not self.tag_library.is_advanced(t))
                adv_n = 0

            if pend_n > 0:
                if show_pend:
                    badges.append((f"⚠️ ?{pend_n} Pending", "#f0883e"))
                tips.append(f"• ⚠️ {pend_n} tag(s) pending approval (excluded from write)")
            if adv_n > 0:
                if show_adv:
                    badges.append((f"◆ {adv_n} Adv", "#f85149"))
                tips.append(f"• ◆ {adv_n} advanced tag(s) detected")
            if active_mismatch_n > 0:
                if show_unmatched:
                    badges.append((f"≠ {active_mismatch_n} Unmatched", "#2dd4bf"))
                tips.append(f"• ≠ {active_mismatch_n} existing tag(s) not in newly detected tags")
            elif total_mismatch_n > 0:
                if show_unmatched:
                    badges.append((f"≠ {total_mismatch_n} Cleared", "#3fb950"))
                tips.append(f"• ≠ {total_mismatch_n} unmatched existing tag(s) cleared")
            if existing_n > 0:
                if show_existing:
                    badges.append((f"🏷️ {existing_n} Existing", "#58a6ff"))
                tips.append(f"• 🏷️ {existing_n} existing tag(s) on file")
            if app_n > 0:
                if show_detected:
                    badges.append((f"✓ {app_n}", "#3fb950"))
                tips.append(f"• ✓ {app_n} approved tag(s) ready")
            elif pend_n == 0 and adv_n == 0:
                if show_detected:
                    badges.append(("○ 0 tags", "#8b949e"))
                tips.append("• 0 tags detected above confidence threshold")

            if pend_n > 0 or active_mismatch_n > 0:
                fname_color = "#e6edf3"
            elif adv_n > 0:
                fname_color = "#f85149"
            elif app_n > 0 or total_mismatch_n > 0:
                fname_color = "#3fb950"
            else:
                fname_color = "#8b949e"

            bg_color = QColor(210, 153, 34, 24) if (pend_n > 0 or active_mismatch_n > 0) else QColor(0, 0, 0, 0)
        else:
            if existing_n > 0:
                if show_existing:
                    badges.append((f"🏷️ {existing_n} Existing", "#58a6ff"))
                tips.append(f"• 🏷️ {existing_n} existing tag(s) on file")
                fname_color = "#58a6ff"
            else:
                fname_color = "#c9d1d9"
            bg_color = QColor(0, 0, 0, 0)

        item.setData(Qt.ItemDataRole.UserRole + 1, {
            "fname": fname,
            "fname_color": fname_color,
            "badges": badges,
            "thumbs_on": thumbs_on,
        })
        item.setText(fname)
        item.setBackground(QBrush(bg_color))
        item.setToolTip("\n".join(tips))

    def _apply_list_filters(self):
        """Apply active Pending / Advanced / Unmatched / Existing filters to the image list."""
        want_pending = hasattr(self, "filter_pending_btn") and self.filter_pending_btn.isChecked()
        want_adv = (
            getattr(self, "advanced_tags_enabled", True)
            and hasattr(self, "filter_advanced_btn")
            and self.filter_advanced_btn.isChecked()
        )
        want_unmatched = hasattr(self, "filter_unmatched_btn") and self.filter_unmatched_btn.isChecked()
        want_existing = hasattr(self, "filter_existing_btn") and self.filter_existing_btn.isChecked()

        if hasattr(self, "filter_all_btn"):
            self.filter_all_btn.setChecked(not (want_pending or want_adv or want_unmatched or want_existing))

        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            p = item.data(Qt.ItemDataRole.UserRole)
            proc = self.processed_tags.get(p, {})
            hide = False
            if want_pending:
                raw_pend = proc.get("pending", [])
                if not getattr(self, "advanced_tags_enabled", True):
                    raw_pend = [t for t in raw_pend if not self.tag_library.is_advanced(t)]
                if len(raw_pend) == 0:
                    hide = True
            if want_adv and not hide:
                if len(proc.get("advanced", [])) == 0:
                    hide = True
            if want_unmatched and not hide:
                if self._count_non_matching_existing_tags(p, include_skipped=True) == 0:
                    hide = True
            if want_existing and not hide:
                if len(self._get_existing_tags(p)) == 0:
                    hide = True
            item.setHidden(hide)

    def _show_all_images_filter(self):
        """Reset all list filters and show every loaded image."""
        for btn_name in ("filter_pending_btn", "filter_advanced_btn", "filter_unmatched_btn", "filter_existing_btn"):
            btn = getattr(self, btn_name, None)
            if btn and btn.isChecked():
                btn.blockSignals(True)
                btn.setChecked(False)
                btn.blockSignals(False)
        self._apply_list_filters()

    def _toggle_pending_filter(self, checked: bool):
        """Filter the image list to only show files with pending tags."""
        self._apply_list_filters()

    def _toggle_advanced_filter(self, checked: bool):
        """Filter the image list to only show files with advanced tags."""
        self._apply_list_filters()

    def _toggle_unmatched_filter(self, checked: bool):
        """Filter the image list to only show files with non-matching existing tags."""
        self._apply_list_filters()

    def _toggle_existing_filter(self, checked: bool):
        """Filter the image list to only show files that have existing metadata tags."""
        self._apply_list_filters()

    def _on_flag_visibility_toggled(self, config_key: str, checked: bool):
        """Save flag badge visibility preference and refresh all list items."""
        self.config[config_key] = checked
        self._save_config()
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            p = item.data(Qt.ItemDataRole.UserRole)
            self._update_image_list_item(item, p)

    def _clear_non_matching_all_images(self):
        """Grey out all non-matching existing tags across every image in the list."""
        if not self.image_paths:
            return
        cleared_tags = 0
        affected_images = 0
        for p in self.image_paths:
            existing = self._get_existing_tags(p)
            if not existing:
                continue
            ctx = self._get_existing_mismatch_context(p)
            skipped = self.skipped_tags.setdefault(p, set())
            img_cleared = 0
            for t in existing:
                norm = normalize_tag(t)
                if norm not in skipped and self._get_existing_tag_mismatch_reason(p, t, ctx):
                    skipped.add(norm)
                    img_cleared += 1
            if img_cleared > 0:
                cleared_tags += img_cleared
                affected_images += 1
                self._refresh_list_item_for_path(p)

        self._update_existing_tags_display()
        if self.selected_path:
            self._refresh_tag_display(self.selected_path)
        self._apply_list_filters()
        self._check_write_button_state()
        if cleared_tags > 0:
            self.status_label.setText(f"Greyed out {cleared_tags} non-matching tag(s) across {affected_images} image(s) ✓")
        else:
            self.status_label.setText("No active non-matching existing tags found across loaded images.")

    def _on_advanced_tags_toggled(self, checked: bool):
        """Toggle global Advanced Tags visibility and writing."""
        self.advanced_tags_enabled = checked
        self.config["advanced_tags_enabled"] = checked
        self._save_config()

        if hasattr(self, "advanced_toggle_btn"):
            self.advanced_toggle_btn.setText("◆ Advanced: ON" if checked else "◇ Advanced: OFF")
        if hasattr(self, "filter_advanced_btn"):
            if not checked and self.filter_advanced_btn.isChecked():
                self.filter_advanced_btn.setChecked(False)
            self.filter_advanced_btn.setVisible(checked)
        if hasattr(self, "library_manager"):
            self.library_manager.set_advanced_visible(checked)

        self._on_library_modified()
        self._update_existing_tags_display()
        state_str = "enabled" if checked else "disabled (hidden & excluded from writes)"
        self.status_label.setText(f"Advanced Tags {state_str}")

    def _toggle_select_all(self):
        visible_items = [
            self.image_list.item(i)
            for i in range(self.image_list.count())
            if not self.image_list.item(i).isHidden()
        ]
        if not visible_items:
            return
        all_checked = all(it.checkState() == Qt.CheckState.Checked for it in visible_items)
        new_state = Qt.CheckState.Unchecked if all_checked else Qt.CheckState.Checked
        for it in visible_items:
            it.setCheckState(new_state)
        self.select_all_btn.setText("Select All" if all_checked else "Deselect All")

    # ── Image Selection & Preview ────────────────────────────────────────────

    def _on_image_selected(self, item: QListWidgetItem):
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self._select_image(path)

    def _on_current_item_changed(self, current: QListWidgetItem, previous: QListWidgetItem):
        if current:
            path = current.data(Qt.ItemDataRole.UserRole)
            if path and path != self.selected_path:
                self._select_image(path)

    def _get_existing_tags(self, path: str) -> list:
        """Retrieve existing tags for a given image path with case and slash normalization."""
        if not path or not self.existing_tags:
            return []
        if path in self.existing_tags:
            return self.existing_tags[path]
        try:
            norm_target = os.path.normcase(os.path.normpath(str(Path(path).resolve())))
            for k, v in self.existing_tags.items():
                if os.path.normcase(os.path.normpath(str(Path(k).resolve()))) == norm_target:
                    return v
        except Exception:
            pass
        return []

    def _update_existing_tags_display(self):
        """Update existing metadata tags chip display for the currently selected image."""
        if not hasattr(self, "existing_flow"):
            return

        while self.existing_flow.count():
            item = self.existing_flow.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        if not self.selected_path:
            self.existing_count_lbl.setText("")
            self.clear_existing_btn.setEnabled(False)
            self.clear_nonmatching_btn.setEnabled(False)
            self.restore_existing_btn.setEnabled(False)
            lbl = QLabel("(No image selected — select an image to inspect or edit existing metadata tags)")
            lbl.setStyleSheet("color: #6e7681; font-style: italic; font-size: 11px; background: transparent; padding: 2px 4px;")
            self.existing_flow.addWidget(lbl)
            return

        existing = self._get_existing_tags(self.selected_path)
        is_reading = (
            (hasattr(self, "meta_reader") and self.meta_reader and self.meta_reader.isRunning())
            or (hasattr(self, "meta_add_reader") and self.meta_add_reader and self.meta_add_reader.isRunning())
        )

        if not existing:
            if is_reading:
                self.existing_count_lbl.setText("(Reading...)")
                lbl = QLabel("Reading existing metadata tags from file...")
                lbl.setStyleSheet("color: #58a6ff; font-style: italic; font-size: 11px; background: transparent; padding: 2px 4px;")
            else:
                self.existing_count_lbl.setText("(0)")
                lbl = QLabel("(No existing metadata tags on this image)")
                lbl.setStyleSheet("color: #6e7681; font-style: italic; font-size: 11px; background: transparent; padding: 2px 4px;")
            self.clear_existing_btn.setEnabled(False)
            self.clear_nonmatching_btn.setEnabled(False)
            self.restore_existing_btn.setEnabled(False)
            self.existing_flow.addWidget(lbl)
            return

        skipped = self.skipped_tags.get(self.selected_path, set())
        n_skipped = sum(1 for t in existing if normalize_tag(t) in skipped)
        n_active = len(existing) - n_skipped

        if n_skipped == 0:
            self.existing_count_lbl.setText(f"({len(existing)} tags)")
        else:
            self.existing_count_lbl.setText(f"({n_active} kept / {len(existing)} total)")

        self.clear_existing_btn.setEnabled(n_active > 0)
        self.restore_existing_btn.setEnabled(n_skipped > 0)

        ctx = self._get_existing_mismatch_context(self.selected_path)
        adv_enabled = ctx[0]
        n_nonmatching_active = 0

        for t in existing:
            norm = normalize_tag(t)
            is_skp = norm in skipped
            is_adv = adv_enabled and self.tag_library.is_advanced(t)
            mismatch_reason = self._get_existing_tag_mismatch_reason(self.selected_path, t, ctx)
            if mismatch_reason and not is_skp:
                n_nonmatching_active += 1

            chip = TagChip(
                t,
                "existing",
                is_skipped=is_skp,
                source_raw_tag=t,
                is_advanced=is_adv,
                mismatch_reason=mismatch_reason,
            )
            chip.toggled.connect(lambda _, t_name=t: self._toggle_tag_skip(t_name, self.selected_path))
            chip.aliased.connect(lambda t_name, pos: self._alias_tag(t_name, pos, self.selected_path))
            chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, self.selected_path))
            self.existing_flow.addWidget(chip)

        self.clear_nonmatching_btn.setEnabled(n_nonmatching_active > 0)

    def _clear_all_existing_tags(self):
        """Grey out (skip) all existing tags for the currently selected image."""
        if not self.selected_path:
            return
        existing = self._get_existing_tags(self.selected_path)
        if not existing:
            return
        if self.selected_path not in self.skipped_tags:
            self.skipped_tags[self.selected_path] = set()

        for t in existing:
            self.skipped_tags[self.selected_path].add(normalize_tag(t))

        self._update_existing_tags_display()
        self._refresh_tag_display(self.selected_path)
        self._refresh_list_item_for_path(self.selected_path)
        self._check_write_button_state()

    def _clear_non_matching_existing_tags(self):
        """Grey out (skip) existing tags that don't match detected tags or library rules."""
        if not self.selected_path:
            return
        existing = self._get_existing_tags(self.selected_path)
        if not existing:
            return
        if self.selected_path not in self.skipped_tags:
            self.skipped_tags[self.selected_path] = set()

        ctx = self._get_existing_mismatch_context(self.selected_path)
        for t in existing:
            if self._get_existing_tag_mismatch_reason(self.selected_path, t, ctx):
                self.skipped_tags[self.selected_path].add(normalize_tag(t))

        self._update_existing_tags_display()
        self._refresh_tag_display(self.selected_path)
        self._refresh_list_item_for_path(self.selected_path)
        self._check_write_button_state()

    def _restore_all_existing_tags(self):
        """Restore all greyed-out existing tags for the currently selected image."""
        if not self.selected_path:
            return
        existing = self._get_existing_tags(self.selected_path)
        if not existing or self.selected_path not in self.skipped_tags:
            return

        for t in existing:
            self.skipped_tags[self.selected_path].discard(normalize_tag(t))

        self._update_existing_tags_display()
        self._refresh_tag_display(self.selected_path)
        self._refresh_list_item_for_path(self.selected_path)
        self._check_write_button_state()

    def _check_write_button_state(self):
        """Enable Write buttons if images are loaded, ExifTool is ready, and there are tags or edits."""
        if self.is_processing or not self.image_paths or not self.metadata_handler:
            self.write_btn.setEnabled(False)
            self.quick_write_btn.setEnabled(False)
            return

        has_content = bool(self.processed_tags or self.skipped_tags or self.existing_tags or self.manual_tags)
        self.write_btn.setEnabled(has_content)
        self.quick_write_btn.setEnabled(has_content and self.selected_path is not None)

    def _refresh_manual_tag_completer(self):
        """Populate manual tag autocomplete from approved library tags and aliases."""
        if not hasattr(self, "manual_tag_completer_model"):
            return
        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        suggestions = set()
        for cat, tags_dict in self.tag_library.approved.items():
            for tag, aliases in tags_dict.items():
                if not adv_enabled and self.tag_library.is_advanced(tag):
                    continue
                suggestions.add(format_tag(tag))
                for alias in aliases:
                    suggestions.add(format_tag(alias))
        self.manual_tag_completer_model.setStringList(sorted(suggestions, key=str.lower))

    def _add_manual_tag(self, raw_tag: str):
        """Add a manually typed tag (library or custom) to the currently selected image."""
        if not self.selected_path:
            return
        norm = normalize_tag(raw_tag)
        if not norm:
            return

        # Resolve alias to canonical tag if it's an alias in the library
        status, final_tag, _ = self.tag_library.get_status(raw_tag)
        target_tag = final_tag if status == "approved" else norm

        tags_list = self.manual_tags.setdefault(self.selected_path, [])
        if normalize_tag(target_tag) not in {normalize_tag(t) for t in tags_list}:
            tags_list.append(target_tag)

        # Un-skip if it was previously skipped
        if self.selected_path in self.skipped_tags:
            self.skipped_tags[self.selected_path].discard(normalize_tag(target_tag))

        self._refresh_tag_display(self.selected_path)
        self._check_write_button_state()
        self.status_label.setText(f"Added tag '{format_tag(target_tag)}' to current image ✓")

    def _remove_manual_tag(self, tag: str, path: str):
        """Remove a manually added tag from path."""
        if path not in self.manual_tags:
            return
        norm = normalize_tag(tag)
        self.manual_tags[path] = [t for t in self.manual_tags[path] if normalize_tag(t) != norm]
        if not self.manual_tags[path]:
            del self.manual_tags[path]
        self._refresh_tag_display(path)
        self._check_write_button_state()

    def _select_image(self, path: str):
        self.selected_path = path
        if not self.is_processing:
            self.quick_analyze_btn.setEnabled(True)
        if hasattr(self, "rotate_left_btn"):
            self.rotate_left_btn.setEnabled(True)
            self.rotate_right_btn.setEnabled(True)
            self.flip_h_btn.setEnabled(True)
        if hasattr(self, "open_folder_btn"):
            self.open_folder_btn.setEnabled(True)
        if hasattr(self, "manual_tag_input"):
            self.manual_tag_input.setEnabled(True)
            self.add_manual_tag_btn.setEnabled(True)

        # Show high-res preview via preview_widget
        rot = getattr(self, "image_rotations", {}).get(path, 0)
        self.preview_widget.set_image(path, rotation=rot)

        # Update existing metadata tags
        self._update_existing_tags_display()

        # Refresh tag chips
        self._refresh_tag_display(path)
        self._check_write_button_state()

    def _on_translated_view_changed(self):
        """Update where translated tags appear (in categories, below, or both)."""
        mode = self.translated_mode_combo.currentData() or "in_categories"
        self.translated_display_mode = mode
        self.config["translated_display_mode"] = mode
        self._save_config()
        self._refresh_manual_tag_completer()
        if self.selected_path:
            self._update_existing_tags_display()
            self._refresh_tag_display(self.selected_path)

    def _clear_clip_chips(self):
        if not hasattr(self, "clip_chips_layout"):
            return
        while self.clip_chips_layout.count():
            item = self.clip_chips_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        self.clip_chips_widget.setVisible(False)

    def _populate_clip_chips(self, clip_details: list, clip_tags: dict, skipped_info: list = None) -> bool:
        self._clear_clip_chips()
        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        if clip_details:
            clip_details = [d for d in clip_details if adv_enabled or not d.get("advanced", False)]
        if not clip_details and not clip_tags and not skipped_info:
            return False

        hdr = QLabel("🎯 CLIP:")
        hdr.setStyleSheet("color: #3fb950; font-size: 11px; font-weight: 700; background: transparent; padding: 2px 2px 2px 0;")
        self.clip_chips_layout.addWidget(hdr)

        if clip_details:
            for d in clip_details:
                name = d.get("name", "CLIP")
                trig = ", ".join(format_tag(t) for t in d.get("matched_triggers", [])) or "Always"
                th_pct = int(d.get("threshold", 0.65) * 100)
                winner = d.get("winner")
                scores = d.get("scores", [])

                if winner:
                    label_txt = f"{format_tag(winner[0])} ({winner[1]*100:.1f}%)"
                    fg, bg, border = "#3fb950", "rgba(63, 185, 80, 0.14)", "#2ea043"
                elif d.get("gate_failed"):
                    gs = (d.get("gate_score") or 0.0) * 100.0
                    label_txt = f"{name} ({gs:.1f}%)"
                    fg, bg, border = "#f0883e", "rgba(240, 136, 62, 0.12)", "#d29922"
                else:
                    real_scores = [(t, s) for t, s in scores if t != "(no tag)"]
                    if real_scores:
                        best_t, best_s = real_scores[0]
                        label_txt = f"{format_tag(best_t)} ({best_s*100:.1f}%)"
                    elif scores:
                        label_txt = f"{name} ({scores[0][1]*100:.1f}%)"
                    else:
                        label_txt = name
                    fg, bg, border = "#f0883e", "rgba(240, 136, 62, 0.12)", "#9e6a03"

                tip_lines = [f"<b>{name}</b>", f"Triggered by: {trig}"]
                if d.get("gate_failed"):
                    gs = (d.get("gate_score") or 0.0) * 100.0
                    tip_lines.append(f"Pre-Check Gate: ✗ Failed ({gs:.1f}% &lt; {th_pct}%)")
                else:
                    if d.get("gate_score") is not None:
                        tip_lines.append(f"Pre-Check Gate: ✓ Passed ({d['gate_score']*100:.1f}%)")
                    for t, s in scores:
                        mark = "✓ " if (winner and winner[0] == t) else ""
                        tip_lines.append(f"• {mark}{format_tag(t)}: {s*100:.1f}%")
                    if d.get("replace_tags"):
                        tip_lines.append(f"Replaced: {', '.join(format_tag(rt) for rt in d['replace_tags'])}")
                    tip_lines.append(f"Threshold: {th_pct}%")

                chip = QLabel(label_txt)
                chip.setToolTip("<br>".join(tip_lines))
                chip.setStyleSheet(
                    f"QLabel {{ color: {fg}; background-color: {bg}; border: 1px solid {border}; "
                    f"border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600; }}"
                )
                self.clip_chips_layout.addWidget(chip)
        else:
            for t, s in clip_tags.items():
                chip = QLabel(f"{format_tag(t)} ({s*100:.1f}%)")
                chip.setStyleSheet(
                    "QLabel { color: #3fb950; background-color: rgba(63, 185, 80, 0.14); "
                    "border: 1px solid #2ea043; border-radius: 10px; padding: 2px 8px; font-size: 11px; font-weight: 600; }"
                )
                self.clip_chips_layout.addWidget(chip)

        if skipped_info:
            tip_lines = ["<b>Skipped CLIP Rules:</b>"]
            for gname, reason in skipped_info:
                tip_lines.append(f"• <b>{gname}</b> — {reason}")
            skip_chip = QLabel(f"ⓘ {len(skipped_info)} skipped")
            skip_chip.setToolTip("<br>".join(tip_lines))
            skip_chip.setStyleSheet(
                "QLabel { color: #8b949e; background-color: rgba(139, 148, 158, 0.10); "
                "border: 1px solid #30363d; border-radius: 10px; padding: 2px 8px; font-size: 11px; }"
            )
            self.clip_chips_layout.addWidget(skip_chip)

        self.clip_chips_widget.setVisible(True)
        return True

    def _refresh_tag_display(self, path: str):
        # Clear existing tag chips
        while self.tags_vlayout.count():
            item = self.tags_vlayout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()

        result = self.results.get(path)
        manual_list = self.manual_tags.get(path, [])
        if not result and not manual_list:
            no_tags = QLabel("Click '⚡ Analyze Batch' to detect tags for this image")
            no_tags.setStyleSheet("color: #6e7681; font-style: italic; padding: 10px 0;")
            self.tags_vlayout.addWidget(no_tags)
            self.rating_label.setText("")
            self._clear_clip_chips()
            self.rating_card.setVisible(False)
            return

        if result and "error" in result:
            err_lbl = QLabel(f"Inference error: {result['error']}")
            err_lbl.setStyleSheet("color: #f85149; font-weight: bold; padding: 10px 0;")
            self.tags_vlayout.addWidget(err_lbl)
            self.rating_label.setText("")
            self._clear_clip_chips()
            self.rating_card.setVisible(False)
            return

        # Rating / Caption / CLIP Banner Card
        caption = result.get("caption", "").strip() if result else ""
        ratings = result.get("rating", {}) if result else {}
        clip_tags = result.get("clip_tags", {}) if result else {}
        clip_details = result.get("clip_details", []) if result else []
        skipped_info = []
        if result and self.custom_attributes.get("enabled", False):
            raw_for_clip = result.get("all_tags", [])
            det_for_clip = {normalize_tag(t) for t in raw_for_clip}
            proc_existing = self.processed_tags.get(path)
            if proc_existing:
                det_for_clip.update(normalize_tag(t) for t in proc_existing.get("final_tags", []))
            ran_names = {d.get("name", "") for d in clip_details}
            skipped_info = ClipAttributeEngine.explain_skipped_groups(
                self.custom_attributes.get("groups", []),
                det_for_clip,
                include_advanced=getattr(self, "advanced_tags_enabled", True),
                ran_names=ran_names,
            )
        has_clip = self._populate_clip_chips(clip_details, clip_tags, skipped_info=skipped_info)

        if caption:
            self.rating_label.setText(
                f"<span style='color: #58a6ff;'><b>💬 Caption:</b></span> &nbsp;<span style='color: #e6edf3; font-style: italic;'>\"{caption}\"</span>"
            )
            self.rating_label.setVisible(True)
            self.rating_card.setVisible(True)
        elif ratings:
            parts = [
                f"<span style='color: #8b949e;'>{k.title()}:</span> "
                f"<b style='color: {'#3fb950' if k == 'general' and v > 0.5 else '#f0883e' if v > 0.2 else '#e6edf3'}; font-family: Consolas;'>{v*100:.1f}%</b>"
                for k, v in ratings.items()
            ]
            self.rating_label.setText("<span style='color: #58a6ff;'><b>🛡️ Safety Ratings:</b></span> &nbsp;&nbsp;" + " &nbsp;•&nbsp; ".join(parts))
            self.rating_label.setVisible(True)
            self.rating_card.setVisible(True)
        elif has_clip:
            self.rating_label.setText("")
            self.rating_label.setVisible(False)
            self.rating_card.setVisible(True)
        else:
            self.rating_label.setText("")
            self.rating_label.setVisible(False)
            self.rating_card.setVisible(False)

        # Ensure processed tags are present
        if result and path not in self.processed_tags and "all_tags" in result:
            self.processed_tags[path] = self.tag_library.process_tags(
                result["all_tags"], include_advanced=getattr(self, "advanced_tags_enabled", True)
            )

        processed = self.processed_tags.get(path, {})
        skipped = self.skipped_tags.get(path, set())

        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        approved = processed.get("approved", [])
        translated = processed.get("translated", [])
        pending = processed.get("pending", [])
        blocked = processed.get("blocked", [])

        if not adv_enabled:
            approved = [(t, c) for t, c in approved if not self.tag_library.is_advanced(t)]
            translated = [(orig, final) for orig, final in translated if not self.tag_library.is_advanced(final)]
            pending = [t for t in pending if not self.tag_library.is_advanced(t)]

        # Translation alias mapping: {normalized(final_tag): [original_raw_tag, ...]}
        trans_map = {}
        for orig, final in translated:
            trans_map.setdefault(normalize_tag(final), []).append(orig)
        rule_added = processed.get("rule_added", {})

        # Existing metadata tags on this image (for matching detection)
        existing_raw = self._get_existing_tags(path)
        existing_set = {normalize_tag(t) for t in existing_raw}

        trans_mode = getattr(self, "translated_display_mode", "in_categories")
        in_categories = trans_mode in ("in_categories", "both")
        show_below = trans_mode in ("below", "both")

        # 0. Manually Added Tags Section (if any)
        if manual_list:
            manual_section = QWidget()
            manual_sec_layout = QVBoxLayout(manual_section)
            manual_sec_layout.setContentsMargins(0, 2, 0, 6)
            manual_sec_layout.setSpacing(4)

            m_header = QLabel(
                f"<span style='color: #3fb950; font-size: 12px;'><b>➕ Manually Added</b></span> "
                f"<span style='color: #8b949e; font-size: 11px;'>({len(manual_list)} — left-click to remove)</span>"
            )
            m_header.setStyleSheet("background: transparent; padding: 2px 0;")
            manual_sec_layout.addWidget(m_header)

            m_chips = FlowContainer(margin=2, spacing=5)
            for mt in manual_list:
                norm_mt = normalize_tag(mt)
                status_mt, _, _ = self.tag_library.get_status(mt)
                is_match_mt = norm_mt in existing_set
                is_adv_mt = adv_enabled and self.tag_library.is_advanced(mt)
                chip = TagChip(
                    tag=mt,
                    category_type="approved",
                    is_skipped=False,
                    display_text=format_tag(mt),
                    source_raw_tag=mt,
                    is_existing_match=is_match_mt,
                    is_advanced=is_adv_mt,
                )
                chip.setToolTip(
                    f"Manually added tag: '{format_tag(mt)}' ({'in library' if status_mt == 'approved' else 'custom / non-library'}).\n"
                    f"• Left-click: remove\n• Right-click: library options"
                    + self._build_tag_details_tooltip(mt, mt)
                )
                chip.toggled.connect(lambda _, t_name=mt: self._remove_manual_tag(t_name, path))
                chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                m_chips.addWidget(chip)

            manual_sec_layout.addWidget(m_chips)
            self.tags_vlayout.addWidget(manual_section)

        # 1. Approved & Translated Tags Grouped by Category
        if approved:
            by_cat = {}
            for tag, cat in approved:
                by_cat.setdefault(cat, []).append(tag)

            for cat in sorted(by_cat.keys()):
                cat_tags = by_cat[cat]
                if not cat_tags:
                    continue

                cat_section = QWidget()
                cat_layout = QVBoxLayout(cat_section)
                cat_layout.setContentsMargins(0, 2, 0, 6)
                cat_layout.setSpacing(4)

                header = QLabel(
                    f"<span style='color: #e6edf3; font-size: 12px;'><b>📁 {cat}</b></span> "
                    f"<span style='color: #8b949e; font-size: 11px;'>({len(cat_tags)})</span>"
                )
                header.setStyleSheet("background: transparent; padding: 2px 0;")
                cat_layout.addWidget(header)

                chip_container = FlowContainer(margin=2, spacing=5)
                for t in cat_tags:
                    norm = normalize_tag(t)
                    is_skp = norm in skipped
                    is_adv = adv_enabled and self.tag_library.is_advanced(t)
                    if in_categories and norm in trans_map:
                        orig_list = trans_map[norm]
                        orig = orig_list[0]
                        is_match = (norm in existing_set) or any(normalize_tag(o) in existing_set for o in orig_list)
                        chip = TagChip(
                            tag=t,
                            category_type="translated",
                            is_skipped=is_skp,
                            display_text=format_tag(t),
                            source_raw_tag=orig,
                            is_existing_match=is_match,
                            is_advanced=is_adv,
                        )
                    elif in_categories and norm in rule_added:
                        is_match = norm in existing_set
                        chip = TagChip(
                            tag=t,
                            category_type="translated",
                            is_skipped=is_skp,
                            display_text=format_tag(t),
                            source_raw_tag=t,
                            is_existing_match=is_match,
                            is_advanced=is_adv,
                        )
                    else:
                        is_match = norm in existing_set
                        chip = TagChip(
                            tag=t,
                            category_type="approved",
                            is_skipped=is_skp,
                            source_raw_tag=t,
                            is_existing_match=is_match,
                            is_advanced=is_adv,
                        )

                    chip.toggled.connect(lambda _, t_name=t: self._toggle_tag_skip(t_name, path))
                    chip.aliased.connect(lambda t_name, pos: self._alias_tag(t_name, pos, path))
                    chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                    if norm in rule_added:
                        when_txt = " + ".join(format_tag(w) for w in rule_added[norm])
                        chip.setToolTip(f"{chip.toolTip()}\n• 🔗 Added by tag rule: {when_txt} → {format_tag(t)}")
                    if norm in clip_tags:
                        chip.setToolTip(f"{chip.toolTip()}\n• 🎯 Detected by CLIP ({clip_tags[norm]*100:.1f}%)")
                    extra_tip = self._build_tag_details_tooltip(
                        trans_map[norm][0] if (in_categories and norm in trans_map) else t, t
                    )
                    if in_categories and norm in trans_map and len(trans_map[norm]) > 1:
                        all_orig = ", ".join(f"'{format_tag(o)}'" for o in trans_map[norm])
                        extra_tip += f"\n• All translated aliases: {all_orig}"
                    if extra_tip:
                        chip.setToolTip(f"{chip.toolTip()}{extra_tip}")
                    chip_container.addWidget(chip)

                cat_layout.addWidget(chip_container)
                self.tags_vlayout.addWidget(cat_section)

        # 2. Dedicated Translated Tags Section (when "Below Categories" or "Both" is selected)
        if show_below and translated:
            n_trans_active = sum(1 for orig, final in translated if normalize_tag(final) not in skipped)
            trans_section = QWidget()
            trans_layout = QVBoxLayout(trans_section)
            trans_layout.setContentsMargins(0, 4, 0, 6)
            trans_layout.setSpacing(4)

            header = QLabel(
                f"<span style='color: #bc8cff; font-size: 12px;'><b>⇄ Translated Tags</b></span> "
                f"<span style='color: #8b949e; font-size: 11px;'>({n_trans_active}/{len(translated)}) — mapped via aliases</span>"
            )
            header.setStyleSheet("background: transparent; padding: 2px 0;")
            trans_layout.addWidget(header)

            chip_container = FlowContainer(margin=2, spacing=5)
            for orig, final in translated:
                norm = normalize_tag(final)
                is_skp = norm in skipped
                is_match = (norm in existing_set) or (normalize_tag(orig) in existing_set)
                is_adv = adv_enabled and self.tag_library.is_advanced(final)
                chip = TagChip(
                    tag=final,
                    category_type="translated",
                    is_skipped=is_skp,
                    display_text=f"{format_tag(orig)} → {format_tag(final)}",
                    source_raw_tag=orig,
                    is_existing_match=is_match,
                    is_advanced=is_adv,
                )
                chip.toggled.connect(lambda _, t_name=final: self._toggle_tag_skip(t_name, path))
                chip.aliased.connect(lambda t_name, pos: self._alias_tag(t_name, pos, path))
                chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                extra_tip = self._build_tag_details_tooltip(orig, final)
                if extra_tip:
                    chip.setToolTip(f"{chip.toolTip()}{extra_tip}")
                chip_container.addWidget(chip)

            trans_layout.addWidget(chip_container)
            self.tags_vlayout.addWidget(trans_section)

        # 2b. Dedicated Tag Rules Applied Section (when "Below Categories" or "Both" is selected)
        if show_below and rule_added:
            visible_rules = [
                (target, when_list) for target, when_list in rule_added.items()
                if adv_enabled or not self.tag_library.is_advanced(target)
            ]
            if visible_rules:
                n_rule_active = sum(1 for target, _ in visible_rules if normalize_tag(target) not in skipped)
                rule_section = QWidget()
                rule_layout = QVBoxLayout(rule_section)
                rule_layout.setContentsMargins(0, 4, 0, 6)
                rule_layout.setSpacing(4)

                r_header = QLabel(
                    f"<span style='color: #bc8cff; font-size: 12px;'><b>🔗 Tag Rules Applied</b></span> "
                    f"<span style='color: #8b949e; font-size: 11px;'>({n_rule_active}/{len(visible_rules)}) — added via tag rules</span>"
                )
                r_header.setStyleSheet("background: transparent; padding: 2px 0;")
                rule_layout.addWidget(r_header)

                r_chips = FlowContainer(margin=2, spacing=5)
                for target, when_list in visible_rules:
                    norm = normalize_tag(target)
                    is_skp = norm in skipped
                    is_match = norm in existing_set
                    is_adv = adv_enabled and self.tag_library.is_advanced(target)
                    when_txt = " + ".join(format_tag(w) for w in when_list)
                    chip = TagChip(
                        tag=target,
                        category_type="translated",
                        is_skipped=is_skp,
                        display_text=f"{when_txt} → {format_tag(target)}",
                        source_raw_tag=target,
                        is_existing_match=is_match,
                        is_advanced=is_adv,
                    )
                    chip.setToolTip(f"{chip.toolTip()}\n• 🔗 Added by tag rule: {when_txt} → {format_tag(target)}")
                    chip.toggled.connect(lambda _, t_name=target: self._toggle_tag_skip(t_name, path))
                    chip.aliased.connect(lambda t_name, pos: self._alias_tag(t_name, pos, path))
                    chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                    r_chips.addWidget(chip)

                rule_layout.addWidget(r_chips)
                self.tags_vlayout.addWidget(rule_section)

        # 3. Pending Tags
        if pending:
            n_active = sum(1 for t in pending if normalize_tag(t) not in skipped)
            pending_section = QWidget()
            pending_layout = QVBoxLayout(pending_section)
            pending_layout.setContentsMargins(0, 4, 0, 6)
            pending_layout.setSpacing(4)

            header = QLabel(
                f"<span style='color: #f0883e; font-size: 12px;'><b>? Pending Approval</b></span> "
                f"<span style='color: #8b949e; font-size: 11px;'>({len(pending)} unapproved — excluded from write until approved; ✓: approve, 🔗: alias, ✕: block)</span>"
            )
            header.setStyleSheet("background: transparent; padding: 2px 0;")
            pending_layout.addWidget(header)

            chip_container = FlowContainer(margin=2, spacing=5)
            for t in pending:
                is_skp = normalize_tag(t) in skipped
                is_match = normalize_tag(t) in existing_set
                is_adv = adv_enabled and self.tag_library.is_advanced(t)
                chip = TagChip(
                    tag=t,
                    category_type="pending",
                    is_skipped=is_skp,
                    source_raw_tag=t,
                    is_existing_match=is_match,
                    is_advanced=is_adv,
                )
                chip.toggled.connect(lambda _, t_name=t: self._toggle_tag_skip(t_name, path))
                chip.approved.connect(lambda t_name, pos: self._approve_pending_tag(t_name, pos, path))
                chip.aliased.connect(lambda t_name, pos: self._alias_tag(t_name, pos, path))
                chip.blocked.connect(lambda t_name: self._block_pending_tag(t_name, path))
                chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                chip_container.addWidget(chip)

            pending_layout.addWidget(chip_container)
            self.tags_vlayout.addWidget(pending_section)

        # 4. If no tags detected
        if not approved and not translated and not pending:
            empty_lbl = QLabel("No tags met the confidence threshold. Try lowering the threshold slider.")
            empty_lbl.setStyleSheet("color: #8b949e; font-style: italic; padding: 10px 0;")
            self.tags_vlayout.addWidget(empty_lbl)

        # 5. Blocked Tags (greyed out, interactable to unblock/enable)
        if blocked:
            b_section = QWidget()
            b_layout = QVBoxLayout(b_section)
            b_layout.setContentsMargins(0, 8, 0, 4)
            b_layout.setSpacing(4)

            b_header = QLabel(
                f"<span style='color: #da3633; font-size: 12px;'><b>✗ Blocked</b></span> "
                f"<span style='color: #8b949e; font-size: 11px;'>({len(blocked)} — left-click to unblock &amp; enable)</span>"
            )
            b_header.setStyleSheet("background: transparent; padding: 2px 0;")
            b_layout.addWidget(b_header)

            b_chips = FlowContainer(margin=2, spacing=5)
            for bt in blocked:
                chip = TagChip(
                    tag=bt,
                    category_type="approved",
                    is_skipped=True,
                    display_text=format_tag(bt),
                    source_raw_tag=bt,
                )
                chip.setToolTip(
                    f"Blocked tag: '{format_tag(bt)}'\n"
                    f"• Left-click: unblock & approve into a category\n"
                    f"• Right-click: library options"
                )
                chip.toggled.connect(lambda _, t_name=bt: self._unblock_and_approve_tag(t_name, QCursor.pos(), path))
                chip.menu_requested.connect(lambda raw, canon, cat_type, pos: self._show_tag_context_menu(raw, canon, cat_type, pos, path))
                b_chips.addWidget(chip)

            b_layout.addWidget(b_chips)
            self.tags_vlayout.addWidget(b_section)

        self.tags_vlayout.addStretch()

    def _unblock_and_approve_tag(self, tag: str, global_pos: QPoint, path: str):
        self.tag_library.unblock_tag(tag)
        self._approve_pending_tag(tag, global_pos, path)
        self._on_library_modified()

    def _toggle_tag_skip(self, tag: str, path: str):
        norm = normalize_tag(tag)
        if path not in self.skipped_tags:
            self.skipped_tags[path] = set()

        if norm in self.skipped_tags[path]:
            self.skipped_tags[path].remove(norm)
        else:
            self.skipped_tags[path].add(norm)

        self._refresh_tag_display(path)
        self._update_existing_tags_display()
        self._refresh_list_item_for_path(path)
        self._check_write_button_state()

    def _approve_pending_tag(self, tag: str, global_pos: QPoint, path: str):
        cats = self.tag_library.get_categories() or ["General"]
        popup = CategoryPickerPopup(self, tag, cats, global_pos, tag_library=self.tag_library)
        if popup.exec():
            if popup.result_category:
                self.tag_library.approve_tag(tag, popup.result_category)
                self._on_library_modified()
                self.status_label.setText(f"Approved '{format_tag(tag)}' into {popup.result_category} ✓")
            elif getattr(popup, "result_alias_target", None):
                target = popup.result_alias_target
                self.tag_library.add_alias(target, tag)
                self._on_library_modified()
                self.status_label.setText(f"Aliased '{format_tag(tag)}' → '{format_tag(target)}' ✓")

    def _alias_tag(self, tag: str, global_pos: QPoint = None, path: str = None):
        """Open alias picker dialog to set tag as an alias of an existing approved tag."""
        dialog = AliasPickerPopup(
            self,
            source_tag=tag,
            tag_library=self.tag_library,
            title=f"Set Alias for '{format_tag(tag)}'",
            prompt=f"Choose an existing approved tag that <b>'{format_tag(tag)}'</b> should map to:"
        )
        if dialog.exec() and dialog.result_parent_tag:
            target = dialog.result_parent_tag
            if dialog.keep_original:
                cat = self.tag_library.get_tag_category(tag) or self.tag_library.get_tag_category(target) or "General"
                self.tag_library.approve_tag(tag, cat)
                self.tag_library.add_rule([tag], [target])
                self._on_library_modified()
                self.status_label.setText(f"Linked '{format_tag(tag)}' → + '{format_tag(target)}' (keeping both) ✓")
            else:
                self.tag_library.add_alias(target, tag)
                self._on_library_modified()
                self.status_label.setText(f"Aliased '{format_tag(tag)}' → '{format_tag(target)}' ✓")

    def _alias_pending_tag(self, tag: str, global_pos: QPoint, path: str):
        self._alias_tag(tag, global_pos, path)

    def _block_pending_tag(self, tag: str, path: str):
        self.tag_library.block_tag(tag)
        self._on_library_modified()

    def _build_tag_details_tooltip(self, raw_tag: str, canonical_tag: str) -> str:
        """Build extra tooltip lines showing library category, aliases, tag rules, and CLIP attribute links."""
        lines = []
        canon_norm = normalize_tag(canonical_tag)
        raw_norm = normalize_tag(raw_tag)
        cat = self.tag_library.get_tag_category(canon_norm)
        if cat:
            lines.append(f"• Category: {cat}")
            aliases = self.tag_library.approved.get(cat, {}).get(canon_norm, [])
            if not aliases:
                for k, v in self.tag_library.approved.get(cat, {}).items():
                    if normalize_tag(k) == canon_norm:
                        aliases = v
                        break
            if aliases:
                preview = ", ".join(format_tag(a) for a in aliases[:8])
                if len(aliases) > 8:
                    preview += f" (+{len(aliases) - 8} more)"
                lines.append(f"• Aliases: {preview}")
        if raw_norm != canon_norm:
            lines.append(f"• Translated from alias: '{format_tag(raw_tag)}'")

        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        for rule in self.tag_library.get_rules():
            if not adv_enabled and rule.get("advanced", False):
                continue
            when_list = [normalize_tag(w) for w in rule.get("when", [])]
            add_list = [normalize_tag(a) for a in rule.get("add", [])]
            if canon_norm in when_list or canon_norm in add_list:
                w_txt = " + ".join(format_tag(w) for w in when_list)
                a_txt = ", ".join(format_tag(a) for a in add_list)
                role = "Triggers rule" if canon_norm in when_list else "Added by rule"
                lines.append(f"• 🔗 {role}: {w_txt} → {a_txt}")

        for grp in (self.custom_attributes or {}).get("groups", []):
            if not grp.get("enabled", True):
                continue
            if not adv_enabled and grp.get("advanced", False):
                continue
            gname = grp.get("name", "CLIP")
            raw_when = grp.get("when_tags", [])
            flat_when = []
            for item in raw_when:
                if isinstance(item, (list, tuple)):
                    flat_when.extend(normalize_tag(x) for x in item if isinstance(x, str))
                elif isinstance(item, str):
                    flat_when.append(normalize_tag(item))
            excl = {normalize_tag(x) for x in grp.get("exclude_tags", []) if isinstance(x, str)}
            opt_tags = {normalize_tag(o.get("tag", "")) for o in grp.get("options", []) if isinstance(o, dict) and o.get("tag")}
            roles = []
            if canon_norm in flat_when:
                roles.append("triggers")
            if canon_norm in excl:
                roles.append("NOR-skips")
            if canon_norm in opt_tags:
                roles.append("output option")
            if roles:
                lines.append(f"• 🎯 CLIP '{gname}': {', '.join(roles)}")

        return ("\n" + "\n".join(lines)) if lines else ""

    def _view_tag_in_library(self, tag_name: str):
        if self.content_stack.currentIndex() != 1:
            self._toggle_view()
        self.library_manager.focus_tag(tag_name)

    def _show_tag_context_menu(self, raw_tag: str, canonical_tag: str, category_type: str, global_pos: QPoint, path: str = None):
        """Show small context menu on tag chip: Set as alias, Block Tag, Change Category."""
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background-color: #161b22;
                border: 1px solid #30363d;
                color: #e6edf3;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 18px;
                border-radius: 4px;
                font-size: 11px;
            }
            QMenu::item:selected {
                background-color: #1f6feb;
                color: #ffffff;
            }
        """)

        add_new_act = None
        if self.tag_library.get_status(raw_tag)[0] == "pending":
            add_new_act = menu.addAction("➕ Add as New Tag")
        view_lib_act = menu.addAction("🔍 View Tag in Library")
        alias_act = menu.addAction("🔗 Set as alias")
        add_rule_act = menu.addAction("🧩 Add Tag Rule...")
        make_tag_act = None
        if category_type == "translated" and normalize_tag(raw_tag) != normalize_tag(canonical_tag):
            make_tag_act = menu.addAction(f"🏷️ Make Tag ('{format_tag(raw_tag)}')")
        block_act = menu.addAction("🚫 Block Tag")
        change_cat_act = menu.addAction("📁 Change Category")
        is_adv = self.tag_library.is_advanced(canonical_tag)
        adv_act = menu.addAction("◇ Remove Advanced" if is_adv else "◆ Mark as Advanced")

        action = menu.exec(global_pos)
        if not action:
            return

        if add_new_act and action == add_new_act:
            self._approve_pending_tag(raw_tag, global_pos, path)
        elif action == view_lib_act:
            self._view_tag_in_library(canonical_tag or raw_tag)
        elif action == alias_act:
            self._alias_tag(raw_tag, global_pos, path)
        elif action == add_rule_act:
            dlg = TagRuleDialog(self, self.tag_library, initial_when_tag=canonical_tag)
            if dlg.exec() and dlg.result_when and dlg.result_add:
                self.tag_library.add_rule(dlg.result_when, dlg.result_add, advanced=dlg.result_advanced)
                self._on_library_modified()
                when_txt = " + ".join(format_tag(w) for w in dlg.result_when)
                add_txt = ", ".join(format_tag(a) for a in dlg.result_add)
                self.status_label.setText(f"Added rule: {when_txt} → +{add_txt} ✓")
        elif make_tag_act and action == make_tag_act:
            cats = sorted(self.tag_library.approved.keys()) or ["General"]
            popup = CategoryPickerPopup(
                self,
                raw_tag,
                cats,
                global_pos,
                tag_library=self.tag_library,
                title=f"Convert Alias '{format_tag(raw_tag)}' to Tag"
            )
            if popup.exec() and popup.result_category:
                self.tag_library.remove_alias(canonical_tag, raw_tag)
                self.tag_library.approve_tag(raw_tag, popup.result_category)
                self._on_library_modified()
                self.status_label.setText(f"Converted alias '{format_tag(raw_tag)}' to tag in '{popup.result_category}' ✓")
        elif action == block_act:
            self.tag_library.block_tag(raw_tag)
            self._on_library_modified()
            self.status_label.setText(f"Blocked tag '{format_tag(raw_tag)}' ✓")
        elif action == change_cat_act:
            self._change_tag_category(canonical_tag, global_pos, path)
        elif action == adv_act:
            new_state = self.tag_library.toggle_advanced(canonical_tag)
            self._on_library_modified()
            self._update_existing_tags_display()
            state_msg = "marked as Advanced" if new_state else "removed from Advanced"
            self.status_label.setText(f"'{format_tag(canonical_tag)}' {state_msg} ✓")

    def _change_tag_category(self, tag: str, global_pos: QPoint = None, path: str = None):
        """Open category picker to move or assign tag to a category."""
        norm = self.tag_library.normalize(tag)
        current_cat = None
        for cat, tags in self.tag_library.approved.items():
            if norm in (self.tag_library.normalize(t) for t in tags):
                current_cat = cat
                break

        categories = sorted(self.tag_library.approved.keys())
        available_cats = [c for c in categories if c != current_cat] if current_cat else categories
        if not available_cats:
            available_cats = categories or ["General"]

        title = f"Move '{format_tag(tag)}' to Category" if current_cat else f"Assign Category for '{format_tag(tag)}'"
        popup = CategoryPickerPopup(self, tag, available_cats, global_pos or QCursor.pos(), tag_library=self.tag_library, title=title)
        if popup.exec():
            if popup.result_category:
                new_cat = popup.result_category
                if current_cat:
                    self.tag_library.move_tag(tag, new_cat)
                    self.status_label.setText(f"Moved '{format_tag(tag)}' to '{new_cat}' ✓")
                else:
                    self.tag_library.approve_tag(tag, new_cat)
                    self.status_label.setText(f"Approved '{format_tag(tag)}' into '{new_cat}' ✓")
                self._on_library_modified()
            elif getattr(popup, "result_alias_target", None):
                target = popup.result_alias_target
                self.tag_library.add_alias(target, tag)
                self._on_library_modified()
                self.status_label.setText(f"Aliased '{format_tag(tag)}' → '{format_tag(target)}' ✓")

    def _on_library_modified(self):
        """Reprocess all image tags through updated libraries and refresh."""
        self.custom_attributes = load_custom_attributes()
        if hasattr(self, "run_clip_chk"):
            self.run_clip_chk.blockSignals(True)
            self.run_clip_chk.setChecked(self.custom_attributes.get("enabled", True))
            self.run_clip_chk.blockSignals(False)
        for p, res in self.results.items():
            if "error" not in res and "all_tags" in res:
                self.processed_tags[p] = self.tag_library.process_tags(
                    res["all_tags"], include_advanced=getattr(self, "advanced_tags_enabled", True)
                )

        self._refresh_manual_tag_completer()
        if self.selected_path:
            self._update_existing_tags_display()
            self._refresh_tag_display(self.selected_path)

        # Update badges on image list (batch updates to avoid per-item repaints)
        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        pending_img_count = 0
        adv_img_count = 0
        self.image_list.setUpdatesEnabled(False)
        try:
            for i in range(self.image_list.count()):
                item = self.image_list.item(i)
                p = item.data(Qt.ItemDataRole.UserRole)
                self._update_image_list_item(item, p)
                proc = self.processed_tags.get(p, {})
                pend_list = proc.get("pending", [])
                if not adv_enabled:
                    pend_list = [t for t in pend_list if not self.tag_library.is_advanced(t)]
                if len(pend_list) > 0:
                    pending_img_count += 1
                if adv_enabled and len(proc.get("advanced", [])) > 0:
                    adv_img_count += 1

            total = len(self.image_paths)
            if total > 0:
                badges = []
                if pending_img_count > 0:
                    badges.append(f"<span style='color: #f0883e; font-weight: bold;'>[⚠️ {pending_img_count} pending]</span>")
                if adv_enabled and adv_img_count > 0:
                    badges.append(f"<span style='color: #f85149; font-weight: bold;'>[◆ {adv_img_count} adv]</span>")

                if badges:
                    self.image_count_label.setText(f"{total} images &nbsp;" + " ".join(badges))
                else:
                    self.image_count_label.setText(f"{total} images")

                if hasattr(self, "filter_pending_btn"):
                    self.filter_pending_btn.setText(f"⚠️ Pending ({pending_img_count})")
                if hasattr(self, "filter_advanced_btn"):
                    self.filter_advanced_btn.setText(f"◆ Adv ({adv_img_count})")

            self._apply_list_filters()
        finally:
            self.image_list.setUpdatesEnabled(True)

    # ── Single & Batch Analysis (GPU Accelerated) ────────────────────────────

    def _open_containing_folder(self):
        if not self.selected_path or not os.path.exists(self.selected_path):
            return
        import subprocess
        norm_p = os.path.normpath(self.selected_path)
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", norm_p])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", norm_p])
        else:
            subprocess.Popen(["xdg-open", str(Path(norm_p).parent)])

    def _transform_current_image(self, rot_delta: int = 0, flip_h: bool = False):
        """Rotate or flip the current image file on disk while preserving its original modified date."""
        if not self.selected_path or not os.path.exists(self.selected_path):
            return
        path = self.selected_path
        try:
            st = os.stat(path)
            orig_atime, orig_mtime = st.st_atime, st.st_mtime

            with Image.open(path) as raw_im:
                exif_bytes = raw_im.info.get("exif")
                icc_profile = raw_im.info.get("icc_profile")
                orig_format = raw_im.format or "JPEG"
                im = ImageOps.exif_transpose(raw_im)
                im = (im if im is not None else raw_im).copy()

            if rot_delta % 360 != 0:
                im = im.rotate(-(rot_delta % 360), expand=True)
            if flip_h:
                im = ImageOps.mirror(im)

            save_kwargs = {}
            fmt = orig_format.upper()
            if fmt in ("JPEG", "JPG"):
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                save_kwargs["quality"] = 95
                save_kwargs["subsampling"] = 0
                if exif_bytes:
                    save_kwargs["exif"] = exif_bytes
            if icc_profile:
                save_kwargs["icc_profile"] = icc_profile

            im.save(path, format=orig_format, **save_kwargs)
            if self.metadata_handler:
                try:
                    self.metadata_handler.reset_orientation(path)
                except Exception:
                    pass

            # Restore original file accessed & modified timestamps
            os.utime(path, (orig_atime, orig_mtime))

            if hasattr(self, "image_rotations"):
                self.image_rotations.pop(path, None)
            self.preview_widget.set_image(path)
            self.thumbnail_cache.pop(path, None)
            self._refresh_list_item_for_path(path)
            action_txt = "Flipped horizontally" if flip_h else ("Rotated 90° left" if rot_delta < 0 else "Rotated 90° right")
            self.status_label.setText(f"{action_txt} & saved {Path(path).name} (modified date preserved) ✓")
        except Exception as e:
            QMessageBox.critical(self, "Transform Error", f"Failed to save transformed image:\n\n{e}")

    def _start_single_analysis(self):
        """Run AI inference on only the currently selected/viewed image."""
        if not self.selected_path or self.is_processing:
            return

        path = self.selected_path
        self.is_processing = True
        self.analyze_btn.setEnabled(False)
        self.quick_analyze_btn.setEnabled(False)
        self.quick_write_btn.setEnabled(False)
        if hasattr(self, "manual_tag_input"):
            self.manual_tag_input.setEnabled(False)
            self.add_manual_tag_btn.setEnabled(False)
        self.folder_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Analyzing {Path(path).name} on GPU...")

        self.worker = BatchAnalyzeWorker(
            self.engine,
            [path],
            batch_size=1,
            clip_engine=self.clip_engine,
            custom_attrs=self.custom_attributes,
            tag_library=self.tag_library,
            include_advanced=getattr(self, "advanced_tags_enabled", True),
            rotations=getattr(self, "image_rotations", {}),
        )
        self.worker.progress.connect(self._on_analysis_progress)
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.error.connect(self._on_analysis_error)
        self.worker.start()

    def _start_batch_analysis(self):
        if not self.image_paths or self.is_processing:
            return

        # Gather checked items
        selected_paths = []
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected_paths.append(item.data(Qt.ItemDataRole.UserRole))

        if not selected_paths:
            if self.selected_path:
                selected_paths = [self.selected_path]
            else:
                QMessageBox.information(self, "No Images", "Please check or select at least one image to analyze.")
                return

        self._run_analysis_on_paths(selected_paths)

    def _run_analysis_on_paths(self, paths_to_analyze: list):
        """Run batch AI inference on a list of image paths."""
        if not paths_to_analyze or self.is_processing:
            return

        self.is_processing = True
        self.analyze_btn.setEnabled(False)
        self.quick_analyze_btn.setEnabled(False)
        self.quick_write_btn.setEnabled(False)
        if hasattr(self, "manual_tag_input"):
            self.manual_tag_input.setEnabled(False)
            self.add_manual_tag_btn.setEnabled(False)
        self.folder_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Starting analysis on {len(paths_to_analyze)} image(s)...")

        self.worker = BatchAnalyzeWorker(
            self.engine,
            paths_to_analyze,
            batch_size=16,
            clip_engine=self.clip_engine,
            custom_attrs=self.custom_attributes,
            tag_library=self.tag_library,
            include_advanced=getattr(self, "advanced_tags_enabled", True),
            rotations=getattr(self, "image_rotations", {}),
        )
        self.worker.progress.connect(self._on_analysis_progress)
        self.worker.finished.connect(self._on_analysis_finished)
        self.worker.error.connect(self._on_analysis_error)
        self.worker.start()

    def _on_analysis_progress(self, current, total, path, status):
        pct = int((current / total) * 100) if total else 0
        self.progress_bar.setValue(pct)
        self.status_label.setText(f"Analyzing {current}/{total} on GPU — {Path(path).name}")

    def _on_analysis_finished(self, results):
        self.results.update(results)
        self.is_processing = False
        self.analyze_btn.setEnabled(len(self.image_paths) > 0)
        self.quick_analyze_btn.setEnabled(self.selected_path is not None)
        self.folder_btn.setEnabled(True)
        self.write_btn.setEnabled(True)
        self.progress_bar.setVisible(False)

        self._on_library_modified()
        if self.selected_path:
            self._select_image(self.selected_path)
        elif self.image_paths:
            self._select_image(self.image_paths[0])

        count = len(results)
        if count == 1:
            name = Path(list(results.keys())[0]).name
            self.status_label.setText(f"Analysis complete for {name}! ✓")
        else:
            self.status_label.setText(f"Analysis complete! Processed {count} images on GPU ✓")

    def _on_analysis_error(self, err):
        self.is_processing = False
        self.analyze_btn.setEnabled(len(self.image_paths) > 0)
        self.quick_analyze_btn.setEnabled(self.selected_path is not None)
        self.folder_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        self.status_label.setText(f"Analysis Error: {err}")
        QMessageBox.critical(self, "Error", f"AI inference failed:\n\n{err}")

    # ── Batch Exif Metadata Write (High Speed) ───────────────────────────────

    def _start_batch_write(self):
        """Write active tags to all checked images in the list."""
        checked_paths = []
        for i in range(self.image_list.count()):
            item = self.image_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                checked_paths.append(item.data(Qt.ItemDataRole.UserRole))
        self._start_write_for_paths(checked_paths)

    def _start_single_write(self):
        """Write active tags to only the currently viewed image."""
        if not self.selected_path:
            return
        self._start_write_for_paths([self.selected_path])

    def _start_write_for_paths(self, paths: list):
        if not self.metadata_handler:
            self._setup_exiftool(then_write=True)
            return

        tag_map = {}
        adv_enabled = getattr(self, "advanced_tags_enabled", True)
        for p in paths:
            existing = self._get_existing_tags(p)
            proc = self.processed_tags.get(p, {})
            # Only approved and translated tags are written; pending (unapproved) tags are strictly excluded
            ai_tags = proc.get("final_tags", [])
            skipped = self.skipped_tags.get(p, set())

            # Active existing tags (not greyed out / skipped)
            active_existing = [t for t in existing if normalize_tag(t) not in skipped]

            # Active AI detected tags (only approved/translated, not skipped; exclude advanced if disabled)
            active_ai = [
                t for t in ai_tags
                if normalize_tag(t) not in skipped
                and (adv_enabled or not self.tag_library.is_advanced(t))
            ]

            # Manually added tags (library or custom non-library tags)
            active_manual = [
                t for t in self.manual_tags.get(p, [])
                if normalize_tag(t) not in skipped
            ]

            # Target tags to write: merged, deduplicated, sorted alphabetically
            desired = self.metadata_handler._deduplicate_and_sort(active_existing + active_ai + active_manual)

            # Check if desired tags differ from what is currently on disk
            norm_existing = [self.metadata_handler._normalize(t) for t in existing]
            norm_desired = [self.metadata_handler._normalize(t) for t in desired]

            if norm_existing != norm_desired:
                tag_map[p] = desired

        if not tag_map:
            QMessageBox.information(
                self,
                "Tags Up to Date",
                "No metadata changes to write for the selected image(s).\nAll active tags already match the files."
            )
            return

        # Confirm before writing tags to disk
        count = len(tag_map)
        plural = "s" if count != 1 else ""
        confirm_msg = (
            f"Are you sure you want to write tags to {count} image file{plural}?\n\n"
            f"• Original modified/access dates will be preserved.\n"
            f"• Active tags will be written and greyed-out tags will be removed.\n"
            f"• Unapproved pending tags are excluded."
        )
        reply = QMessageBox.question(
            self,
            "Confirm Write Tags",
            confirm_msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.status_label.setText("Tag write cancelled.")
            return

        self.is_processing = True
        self.write_btn.setEnabled(False)
        self.quick_write_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.status_label.setText(f"Writing metadata to {len(tag_map)} file{plural}...")

        self.write_worker = BatchWriteWorker(self.metadata_handler, tag_map)
        self.write_worker.progress.connect(lambda cur, tot, p, msg: self.status_label.setText(msg))
        self.write_worker.finished.connect(self._on_write_finished)
        self.write_worker.error.connect(lambda err: QMessageBox.critical(self, "Write Error", err))
        self.write_worker.start()

    def _on_write_finished(self, results):
        self.is_processing = False
        self.progress_bar.setVisible(False)
        success_count = sum(1 for v in results.values() if v)
        self.status_label.setText(f"Metadata write complete! Updated {success_count}/{len(results)} files.")

        # Update in-memory existing tags with the newly merged and sorted tags
        if self.metadata_handler and hasattr(self.metadata_handler, "last_merged_tags"):
            for path, written_tags in self.metadata_handler.last_merged_tags.items():
                self.existing_tags[path] = written_tags
                self.manual_tags.pop(path, None)
                if path in self.skipped_tags:
                    self.skipped_tags[path].clear()
                self._refresh_list_item_for_path(path)

            self._update_existing_tags_display()
            if self.selected_path:
                self._refresh_tag_display(self.selected_path)

        self._check_write_button_state()
        QMessageBox.information(self, "Write Complete", f"Successfully written tags to {success_count} image(s)!")


# ── Application Entry Point ──────────────────────────────────────────────────

def main():
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("autophototagger.desktop.app.v1")
    except Exception:
        pass

    app = QApplication(sys.argv)
    if APP_ICON_PNG.exists():
        app.setWindowIcon(QIcon(str(APP_ICON_PNG)))
    app.setStyleSheet(DARK_STYLE)
    window = AutoPhotoTaggerApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
