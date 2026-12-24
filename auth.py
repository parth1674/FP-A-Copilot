"""Password hashing (scrypt) and signed, expiring session tokens. Standard library only."""
import hashlib, hmac, os, secrets, time

def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    return salt + "$" + hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()

def check_password(password, stored):
    return hmac.compare_digest(hash_password(password, stored.split("$")[0]), stored)

def _sign(body):
    key = os.getenv("SESSION_SECRET") or os.getenv("ADMIN_TOKEN")
    if not key:
        raise RuntimeError("Set SESSION_SECRET or ADMIN_TOKEN in .env")
    return hmac.new(f"session:{key}".encode(), body.encode(), hashlib.sha256).hexdigest()

def make_token(user, hours=8):
    body = f"{user}|{int(time.time()) + hours * 3600}"
    return f"{body}|{_sign(body)}"

def read_token(token):
    try:
        user, expires, sig = token.split("|")
        if hmac.compare_digest(sig, _sign(f"{user}|{expires}")) and int(expires) > time.time():
            return user
    except (ValueError, TypeError):
        pass
