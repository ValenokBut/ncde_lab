"""One entry point. Load only the requested experiment."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "train": ("train", "Обучить одну модель Dense или Mixed"),
    "train-grid": ("grid", "Обучить выбранные модели по сетке режимов и сидов"),
    "active-first": ("active.first", "Первый эксперимент с 5 начальными точками"),
    "active": ("active.run", "Второй эксперимент на замороженных весах и два ранних протокола"),
    "paired": ("active.statistics", "Парные интервалы по траекториям"),
    "hotspots": ("analysis.hotspots", "Эффект локальных изгибов и top-k"),
    "summarize": ("analysis.summary", "Сводка и графики hotspots"),
    "time": ("analysis.time_corr", "Зависимость от времени и длины промежутка"),
    "sensitivity": ("analysis.mechanism", "Разложение чувствительности по интервалам"),
    "slopes": ("analysis.slopes", "Наклоны для чувствительности и компенсации скобок"),
    "coverage": ("bounds.coverage", "Покрытие радиуса при разных оценках L"),
    "tightness": ("bounds.tightness", "Разброс на реальных записях и ширина интервала"),
    "diagnostics": ("bounds.diagnose", "Сравнение оценок L, M и их сочетаний"),
    "augment": ("robustness.augment", "Обучение с геометрическими аугментациями"),
    "compare": ("robustness.compare", "Сравнение результатов аугментации"),
    "epsilon": ("robustness.epsilon", "Атаки на модели из эксперимента с аугментациями"),
    "robust": ("robustness.robust", "Дообучение, атаки и интервальные оценки для Mixed Cubic"),
    "magnet": ("magnet.experiment", "MagNet T37 и N87, 8 или 12 методов"),
    "theory": ("theory", "Численные проверки T1, T2, T3b, T3c без обучения"),
    "verify": ("verify", "Сверка с таблицами отчёта без обучения"),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="NCDE · CharacterTrajectories и MagNet",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, (_, help_text) in COMMANDS.items():
        sub.add_parser(name, help=help_text, add_help=False)
    selected = parser.parse_args(argv[:1])
    module = import_module("ncde." + COMMANDS[selected.command][0])
    try:
        return module.main(argv[1:])
    except FileNotFoundError as e:
        parser.error(str(e))
