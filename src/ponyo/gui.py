"""Ponyo desktop app: drag an image in and compare compression methods."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .comparisons import CompressionResult, compress_and_compare

SUPPORTED = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)"


def human_size(value: int) -> str:
    units = ("B", "KB", "MB", "GB")
    number = float(value)
    for unit in units:
        if number < 1024 or unit == units[-1]:
            return f"{number:.1f} {unit}" if unit != "B" else f"{int(number)} B"
        number /= 1024
    return f"{number:.1f} GB"


class DropArea(QFrame):
    file_dropped = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setObjectName("dropArea")
        self.setMinimumHeight(150)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = QLabel("Drop an image here")
        title.setObjectName("dropTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle = QLabel("or choose a file below · PNG, JPEG, WebP, BMP, TIFF")
        subtitle.setObjectName("muted")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        layout.addWidget(subtitle)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.file_dropped.emit(url.toLocalFile())
                event.acceptProposedAction()
                return
        event.ignore()


class CompressionWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    progress = Signal(str)

    def __init__(self, source: Path, output_dir: Path) -> None:
        super().__init__()
        self.source = source
        self.output_dir = output_dir

    def run(self) -> None:
        try:
            results = compress_and_compare(
                self.source, self.output_dir, progress=self.progress.emit
            )
            self.finished.emit(results)
        except Exception as exc:  # noqa: BLE001 - surface unexpected worker failures in the UI
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Ponyo · Image Compression")
        self.setMinimumSize(980, 700)
        self.source: Path | None = None
        self.output_dir: Path | None = None
        self.thread: QThread | None = None
        self.worker: CompressionWorker | None = None
        self.results: list[CompressionResult] = []
        self._build_ui()
        model_path = Path.home() / ".ponyo" / "model.json"
        self.model_status.setText(
            "Learned predictor ready" if model_path.is_file()
            else "No trained model installed · Ponyo reference predictor is active"
        )

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(28, 24, 28, 24)
        outer.setSpacing(16)

        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel("ponyo")
        title.setObjectName("brand")
        tagline = QLabel("Image compression, side by side.")
        tagline.setObjectName("muted")
        brand.addWidget(title)
        brand.addWidget(tagline)
        header.addLayout(brand)
        header.addStretch(1)
        self.model_status = QLabel("Checking model…")
        self.model_status.setObjectName("modelStatus")
        header.addWidget(self.model_status)
        outer.addLayout(header)

        self.drop_area = DropArea()
        self.drop_area.file_dropped.connect(self._on_file)
        outer.addWidget(self.drop_area)

        actions = QHBoxLayout()
        self.choose_button = QPushButton("Choose image")
        self.choose_button.clicked.connect(self._choose_image)
        self.folder_button = QPushButton("Choose output folder")
        self.folder_button.clicked.connect(self._choose_folder)
        self.folder_label = QLabel("Default: beside the image")
        self.folder_label.setObjectName("muted")
        actions.addWidget(self.choose_button)
        actions.addWidget(self.folder_button)
        actions.addWidget(self.folder_label, 1)
        outer.addLayout(actions)

        self.source_label = QLabel("No image selected")
        self.source_label.setObjectName("sourceLabel")
        outer.addWidget(self.source_label)

        self.status_label = QLabel("Choose or drop an image to start.")
        self.status_label.setObjectName("muted")
        outer.addWidget(self.status_label)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.hide()
        outer.addWidget(self.progress)

        section = QHBoxLayout()
        section_title = QLabel("Compression results")
        section_title.setObjectName("sectionTitle")
        section.addWidget(section_title)
        section.addStretch(1)
        self.open_folder_button = QPushButton("Open results folder")
        self.open_folder_button.clicked.connect(self._open_output_folder)
        self.open_folder_button.setEnabled(False)
        section.addWidget(self.open_folder_button)
        outer.addLayout(section)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Method", "Type", "Output size", "Saved vs raw pixels", "Encode time", "Result"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.itemDoubleClicked.connect(self._open_selected_file)
        outer.addWidget(self.table, 1)

        note = QLabel(
            "Positive % means a smaller file than the uncompressed pixel buffer. Negative % means it is larger. "
            "Lossy methods trade image fidelity for size; lossless methods preserve pixels. Every codec receives identical decoded RGB/RGBA pixels."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        outer.addWidget(note)

        self.setCentralWidget(root)
        self.setStyleSheet(
            """
            QWidget#root { background: #10131b; color: #eef1f8; font-family: -apple-system, Arial; }
            QLabel#brand { color: #f4f5fb; font-size: 32px; font-weight: 800; letter-spacing: 1px; }
            QLabel#muted { color: #929bad; font-size: 12px; }
            QLabel#modelStatus { color: #8fc7ad; background: #1a2927; border: 1px solid #29433b;
                border-radius: 10px; padding: 8px 12px; font-size: 11px; }
            QLabel#dropTitle { color: #f4f5fb; font-size: 19px; font-weight: 650; }
            QFrame#dropArea { background: #171c28; border: 2px dashed #46536b; border-radius: 16px; }
            QFrame#dropArea:hover { border-color: #91a9d8; background: #1a2231; }
            QLabel#sourceLabel { color: #cbd3e2; font-size: 13px; padding: 2px; }
            QLabel#sectionTitle { font-size: 17px; font-weight: 700; }
            QPushButton { background: #27344a; color: #f2f5fb; border: 1px solid #3b4b67;
                border-radius: 9px; padding: 10px 15px; font-weight: 600; }
            QPushButton:hover { background: #344563; }
            QPushButton:disabled { color: #697386; background: #1b202b; border-color: #2b3442; }
            QProgressBar { border: 0; border-radius: 3px; background: #242c3a; height: 6px; }
            QProgressBar::chunk { background: #91a9d8; border-radius: 3px; }
            QTableWidget { background: #151a25; alternate-background-color: #191f2c;
                gridline-color: #2a3343; border: 1px solid #2a3343; border-radius: 10px; }
            QHeaderView::section { background: #202838; color: #aeb9ca; padding: 10px;
                border: 0; font-weight: 650; }
            QTableWidget::item { padding: 9px; border-bottom: 1px solid #252d3a; }
            QTableWidget::item:selected { background: #344563; }
            """
        )

    def _choose_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Choose an image", "", SUPPORTED)
        if filename:
            self._on_file(filename)

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose output folder")
        if folder:
            self.output_dir = Path(folder)
            self.folder_label.setText(str(self.output_dir))

    def _on_file(self, filename: str) -> None:
        path = Path(filename).expanduser()
        if not path.is_file():
            QMessageBox.warning(self, "Ponyo", "That file could not be found.")
            return
        self.source = path
        if self.output_dir is None:
            self.output_dir = path.resolve().parent / f"{path.stem}_ponyo_results"
        self.folder_label.setText(str(self.output_dir))
        self.source_label.setText(f"Selected: {path.name} · {human_size(path.stat().st_size)}")
        self._start_compression()

    def _start_compression(self) -> None:
        if self.source is None or self.output_dir is None:
            return
        self.choose_button.setEnabled(False)
        self.folder_button.setEnabled(False)
        self.open_folder_button.setEnabled(False)
        self.table.setRowCount(0)
        self.status_label.setText("Preparing comparison…")
        self.progress.setRange(0, 0)
        self.progress.show()

        self.thread = QThread(self)
        self.worker = CompressionWorker(self.source, self.output_dir)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.status_label.setText)
        self.worker.finished.connect(self._finished)
        self.worker.failed.connect(self._failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _finished(self, results: object) -> None:
        self.results = list(results)
        self.table.setRowCount(len(self.results))
        for row, result in enumerate(self.results):
            saved = f"{result.reduction_percent:+.1f}%"
            if result.status != "ok":
                saved = "Unavailable"
            values = [
                result.method,
                result.kind,
                human_size(result.output_bytes) if result.status == "ok" else "—",
                saved,
                f"{result.elapsed_seconds:.2f} s" if result.status == "ok" else "—",
                Path(result.output_path).name if result.output_path else result.detail,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(result.detail or result.output_path)
                if column == 3 and result.status == "ok":
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, column, item)
        self.progress.hide()
        self.choose_button.setEnabled(True)
        self.folder_button.setEnabled(True)
        self.open_folder_button.setEnabled(True)
        self.status_label.setText(
            f"Done · {len([item for item in self.results if item.status == 'ok'])} formats saved to {self.output_dir}"
        )

    def _failed(self, message: str) -> None:
        self.progress.hide()
        self.choose_button.setEnabled(True)
        self.folder_button.setEnabled(True)
        self.status_label.setText("Compression failed.")
        QMessageBox.critical(self, "Ponyo could not compress this image", message)

    def _open_output_folder(self) -> None:
        if self.output_dir and self.output_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_dir)))

    def _open_selected_file(self, item: QTableWidgetItem) -> None:
        row = item.row()
        if 0 <= row < len(self.results):
            path = self.results[row].output_path
            if path and Path(path).is_file():
                QDesktopServices.openUrl(QUrl.fromLocalFile(path))


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
