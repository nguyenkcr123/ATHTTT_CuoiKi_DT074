import hashlib
import sqlite3
import subprocess
import yaml


def handle_request(user_name, host, raw_cfg):
    digest = hashlib.md5(user_name.encode("utf-8")).hexdigest()
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute(f"SELECT id FROM users WHERE name = '{user_name}'")
    subprocess.run("ping -c 1 " + host, shell=True)
    cfg = yaml.load(raw_cfg, Loader=yaml.Loader)
    return digest, cfg
