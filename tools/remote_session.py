"""Optional development helper: verified SSH, source-only sync, no deletion.

Password is read with getpass and kept only in process memory. Host keys must
already exist in the user's known_hosts. This helper never adds host keys.
Requires paramiko; neither host address nor credentials are stored in the repo.
"""
import argparse
import getpass
import posixpath
import shlex
import stat
import sys
import time
from pathlib import Path

import paramiko

from release_check import public_files


def ensure_directory(sftp, path):
    try:
        entry = sftp.lstat(path)
        if not stat.S_ISDIR(entry.st_mode):
            raise ValueError(f"Remote path is not a real directory: {path}")
    except FileNotFoundError:
        parent = posixpath.dirname(path)
        if parent != path:
            ensure_directory(sftp, parent)
        sftp.mkdir(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True, help="user@hostname")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--remote-root", required=True)
    parser.add_argument("--sync", action="store_true", help="Copy public source files only; preserve all other files")
    parser.add_argument("--command")
    parser.add_argument("--download", nargs=2, metavar=("REMOTE_RELATIVE_FILE", "LOCAL_NEW_FILE"))
    args = parser.parse_args()
    user, sep, host = args.host.partition("@")
    if not sep or not host or not user:
        raise ValueError("Expected user@host")
    root = posixpath.normpath(args.remote_root)
    if not root.startswith("/") or root in {"/", "/root", "/home", "/tmp", "/var"}:
        raise ValueError("Specify an explicit project directory, not a broad root")
    secret = getpass.getpass("SSH password (not stored): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(host, port=args.port, username=user, password=secret,
                       look_for_keys=False, allow_agent=False, timeout=10, banner_timeout=15, auth_timeout=15)
        secret = None
        client.get_transport().set_keepalive(15)
        with client.open_sftp() as sftp:
            ensure_directory(sftp, root)
            if sftp.normalize(root) != root:
                raise ValueError("Remote project root must be canonical, not a symlink")
            if args.sync:
                local_root = Path(__file__).resolve().parents[1]
                count = 0
                for path in public_files(local_root):
                    if path.is_symlink():
                        raise ValueError("Refusing to upload a local symlink")
                    relative = path.relative_to(local_root).as_posix()
                    remote = posixpath.join(root, relative)
                    ensure_directory(sftp, posixpath.dirname(remote))
                    try:
                        entry = sftp.lstat(remote)
                        if not stat.S_ISREG(entry.st_mode):
                            raise ValueError(f"Remote destination is not a regular file: {relative}")
                    except FileNotFoundError:
                        pass
                    sftp.put(str(path), remote)
                    count += 1
                print(f"Synced {count} public source files; no remote files deleted.", flush=True)
            if args.download:
                relative, local = args.download
                remote = posixpath.normpath(posixpath.join(root, relative))
                if not remote.startswith(root + "/"):
                    raise ValueError("Download must stay inside the project")
                destination = Path(local)
                if destination.exists():
                    raise FileExistsError(destination)
                destination.parent.mkdir(parents=True, exist_ok=True)
                sftp.get(remote, str(destination))
                print(f"Downloaded {relative}", flush=True)
        if args.command:
            channel = client.get_transport().open_session(timeout=10)
            channel.set_combine_stderr(True)
            channel.exec_command("cd " + shlex.quote(root) + " && " + args.command)
            while True:
                if channel.recv_ready():
                    sys.stdout.buffer.write(channel.recv(65536))
                    sys.stdout.buffer.flush()
                elif channel.exit_status_ready():
                    break
                else:
                    time.sleep(0.1)
            status = channel.recv_exit_status()
            print(f"\nREMOTE_EXIT_STATUS={status}", flush=True)
            raise SystemExit(status)
    finally:
        secret = None
        client.close()


if __name__ == "__main__":
    main()
