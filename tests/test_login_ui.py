import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_test_home = tempfile.TemporaryDirectory(prefix="parkai_login_ui_")

from modules.database import ParkingDatabase
from modules.login_ui import render_login_tabs
from modules.platform_features import PlatformFeatures, dashboard_for_role, pages_for_role


class _RenderScope:
    def __init__(self, ui, panel=None):
        self.ui = ui
        self.panel = panel
        self.previous = None

    def __enter__(self):
        self.previous = self.ui.current_panel
        if self.panel is not None:
            self.ui.current_panel = self.panel
        return self

    def __exit__(self, *_exc):
        self.ui.current_panel = self.previous


class _RecordingStreamlit:
    def __init__(self):
        self.current_panel = None
        self.events = []
        self.text_fields = []
        self.submit_buttons = []
        self.info_messages = []

    def tabs(self, _labels):
        return (_RenderScope(self, "user"), _RenderScope(self, "admin"))

    def form(self, _key):
        return _RenderScope(self)

    def expander(self, _label):
        return _RenderScope(self)

    def title(self, value):
        self.events.append(("title", self.current_panel, value))

    def caption(self, value):
        self.events.append(("caption", self.current_panel, value))

    def subheader(self, value):
        self.events.append(("subheader", self.current_panel, value))

    def info(self, value):
        self.info_messages.append((self.current_panel, value))
        self.events.append(("info", self.current_panel, value))

    def error(self, value):
        self.events.append(("error", self.current_panel, value))

    def success(self, value):
        self.events.append(("success", self.current_panel, value))

    def text_input(self, label, **kwargs):
        field = {"panel": self.current_panel, "label": label, **kwargs}
        self.text_fields.append(field)
        self.events.append(("text_input", self.current_panel, field))
        return ""

    def form_submit_button(self, label, **_kwargs):
        self.submit_buttons.append((self.current_panel, label))
        self.events.append(("submit", self.current_panel, label))
        return False

    def rerun(self):
        raise AssertionError("Login rendering unexpectedly requested a rerun.")


class LoginUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features = PlatformFeatures(Path(_test_home.name) / "isolated.db")
        cls.database = ParkingDatabase(Path(_test_home.name) / "isolated.db")
        with cls.features.connect() as connection:
            cls.admin = cls.features._create_account(
                connection, "admin", "AdminTestPassword!123", "9000000001", "admin"
            )
        cls.user = cls.features.register(
            "ui-driver", "UserTestPassword!123", "9000000002", "Test Driver"
        )

    def test_both_login_forms_render_with_password_masking(self):
        ui = _RecordingStreamlit()
        with patch("modules.login_ui.st", ui):
            render_login_tabs(lambda *_args: None, lambda *_args: {}, lambda _account: None, False)

        fields = {field["key"]: field for field in ui.text_fields if "key" in field}
        self.assertIn("parkai_user_login_name", fields)
        self.assertIn("parkai_user_login_password", fields)
        self.assertIn("parkai_admin_login_name", fields)
        self.assertIn("parkai_admin_login_password", fields)
        self.assertEqual(fields["parkai_user_login_password"]["type"], "password")
        self.assertEqual(fields["parkai_admin_login_password"]["type"], "password")
        self.assertEqual(fields["parkai_admin_login_name"]["panel"], "admin")
        self.assertIn(("user", "Sign In"), ui.submit_buttons)
        self.assertIn(("admin", "Sign In"), ui.submit_buttons)
        self.assertIn(("user", "Create User Account"), ui.submit_buttons)
        self.assertEqual(ui.info_messages[0][0], "admin")

        info_index = next(i for i, event in enumerate(ui.events) if event[0] == "info")
        first_admin_control = next(
            i for i, event in enumerate(ui.events)
            if event[1] == "admin" and event[0] in {"text_input", "submit"}
        )
        self.assertLess(info_index, first_admin_control)

    def test_existing_admin_authenticates_and_user_role_is_rejected(self):
        account = self.features.authenticate_for_role(
            "admin", "AdminTestPassword!123", "admin"
        )
        self.assertEqual(account["account_id"], self.admin["account_id"])
        self.assertIsNone(
            self.features.authenticate_for_role("admin", "incorrect", "admin")
        )
        self.assertIsNone(
            self.features.authenticate_for_role(
                "admin", "AdminTestPassword!123", "user"
            )
        )
        self.assertEqual(dashboard_for_role(account["role"]), "Admin Dashboard")
        self.assertIn("Admin Dashboard", pages_for_role("admin"))
        self.assertNotIn("Admin Dashboard", pages_for_role("user"))

    def test_user_authentication_is_preserved(self):
        account = self.features.authenticate_for_role(
            "ui-driver", "UserTestPassword!123", "user"
        )
        self.assertEqual(account["account_id"], self.user["account_id"])
        self.assertIsNone(
            self.features.authenticate_for_role(
                "ui-driver", "UserTestPassword!123", "admin"
            )
        )


if __name__ == "__main__":
    unittest.main()
