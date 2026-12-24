import auth

def test_password_and_session(monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    stored = auth.hash_password("password123")
    assert auth.check_password("password123", stored) and not auth.check_password("wrong-pass", stored)
    token = auth.make_token("demo")
    assert auth.read_token(token) == "demo" and auth.read_token(token + "0") is None
