"""Проверки меню на русском и валидации полей (окно открывается и сразу закрывается)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import hand_hello as H


class ValidateSettingsTests(unittest.TestCase):
    def test_valid_values(self):
        values, error = H.validate_settings("1", "2,5", "0.4", "0.7")
        self.assertIsNone(error)
        self.assertEqual(values, {"camera_index": 1, "cooldown": 2.5,
                                  "hold": 0.4, "confidence": 0.7})

    def test_errors(self):
        cases = [
            ("abc", "3", "0.35", "0.6"),      # не число
            ("0", "-1", "0.35", "0.6"),       # пауза меньше нуля
            ("0", "3", "0.35", "5"),          # порог больше 0.95
            ("1.5", "3", "0.35", "0.6"),      # камера должна быть целой
            ("", "3", "0.35", "0.6"),         # пустое поле
        ]
        for fields in cases:
            with self.subTest(fields=fields):
                values, error = H.validate_settings(*fields)
                self.assertIsNone(values)
                self.assertIsNotNone(error)


class MenuSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import tkinter as tk
            cls.tk = tk
            probe = tk.Tk()
            probe.destroy()
        except Exception as exc:  # нет дисплея — пропускаем только UI-часть
            raise unittest.SkipTest(f"Tk недоступен: {exc}")

    def test_menu_opens_and_closes(self):
        import tkinter as tk

        original = tk.Tk.mainloop

        def patched(self):
            self.after(250, self.destroy)
            original(self)

        tk.Tk.mainloop = patched
        try:
            result = H.run_menu(H.Config())
        finally:
            tk.Tk.mainloop = original
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
