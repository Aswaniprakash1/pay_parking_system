"""Shared Streamlit login interface used by user and admin sign-in tabs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st


def render_login_tabs(
    authenticate_for_role: Callable[[str, str, str], dict[str, Any] | None],
    register_user: Callable[[str, str, str, str], dict[str, Any]],
    on_authenticated: Callable[[dict[str, Any]], None],
    admin_setup_password_configured: bool,
) -> None:
    """Render both login forms and user registration without hiding admin controls."""
    st.title("ParkAI sign in")
    st.caption("Sign in to manage bookings and view account-specific information.")
    user_login_tab, admin_login_tab = st.tabs(["USER LOGIN", "ADMIN LOGIN"])

    with user_login_tab:
        st.subheader("User Login")
        with st.form("parkai_user_login_form"):
            user_login_name = st.text_input("Username", key="parkai_user_login_name")
            user_login_password = st.text_input(
                "Password", type="password", key="parkai_user_login_password"
            )
            user_login_clicked = st.form_submit_button("Sign In", type="primary")
        if user_login_clicked:
            account = authenticate_for_role(user_login_name, user_login_password, "user")
            if account:
                on_authenticated(account)
                st.rerun()
            st.error("User sign in failed. Check your user credentials or account status.")

        with st.expander("Create User Account"):
            with st.form("parkai_register_form"):
                reg_name = st.text_input("Full name", key="account_reg_name")
                reg_phone = st.text_input("Mobile number", key="account_reg_phone")
                reg_username = st.text_input("Username", key="account_reg_username")
                reg_password = st.text_input(
                    "Password (10+ characters)", type="password", key="account_reg_password"
                )
                reg_confirm = st.text_input(
                    "Confirm password", type="password", key="account_reg_confirm"
                )
                register_clicked = st.form_submit_button("Create User Account")
            if register_clicked:
                try:
                    if reg_password != reg_confirm:
                        raise ValueError("Passwords do not match.")
                    account = register_user(reg_username, reg_password, reg_phone, reg_name)
                    on_authenticated(account)
                    st.success("User account created. You are signed in.")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with admin_login_tab:
        st.subheader("Admin Login")
        if not admin_setup_password_configured:
            st.info(
                "An existing administrator can sign in with the saved admin credentials. "
                "PARKAI_ADMIN_PASSWORD in .env is used only to create the initial admin account."
            )
        with st.form("parkai_admin_login_form"):
            admin_login_name = st.text_input("Username", key="parkai_admin_login_name")
            admin_login_password = st.text_input(
                "Password", type="password", key="parkai_admin_login_password"
            )
            admin_login_clicked = st.form_submit_button("Sign In", type="primary")
        if admin_login_clicked:
            account = authenticate_for_role(admin_login_name, admin_login_password, "admin")
            if account:
                on_authenticated(account)
                st.rerun()
            st.error("Admin sign in failed. Check the saved admin credentials or account status.")
