# fep SSH setup (fallback)

Use this when `ssh -o BatchMode=yes fep hostname` fails. First find which case you are in, then give the user only the commands for that case. The user runs anything that asks for a login, code or `sudo`, in their own terminal.

## Diagnose

```bash
ssh -G fep | grep -E '^(hostname|user|identityfile|controlpath) '
ls -la ~/.ssh ~/.ssh/config
```

| Symptom | Cause | Fix |
|---|---|---|
| `Could not resolve hostname fep`, or `ssh -G` shows `hostname fep` | ssh is not reading a `Host fep` entry: it is missing, or `~/.ssh/config` is unreadable (for example owned by root after a `sudo` edit) | Fix the owner (`sudo chown $USER:$USER ~/.ssh/config`, which the user runs), or add the entry (step 2) |
| `Permission denied` immediately | Wrong `User` (Moodle ID) or the key is not installed | Check the Moodle ID; redo step 3 |
| Stops on a login.upb.ro browser prompt or asks for an OTP | Device login needed (MFA) | The user runs `ssh fep` and finishes the login; the ControlMaster socket then serves you for 8 h |
| `ssh -O check fep` says no master running | The socket has expired | Same as above |

## Full setup, for a new machine

1. **Moodle ID** = the user's UPB email before the `@` (form `firstname.lastnameNNNN`).
2. **Config entry** (replace `MOODLE_ID`):
   ```bash
   mkdir -p ~/.ssh/cm && chmod 700 ~/.ssh ~/.ssh/cm
   cat >> ~/.ssh/config <<'EOF'

   Host fep
       HostName fep.grid.pub.ro
       User MOODLE_ID
       IdentityFile ~/.ssh/id_ed25519_fep
       ServerAliveInterval 60
       ControlMaster auto
       ControlPath ~/.ssh/cm/%r@%h:%p
       ControlPersist 8h
   EOF
   chmod 600 ~/.ssh/config
   ```
   Run as the normal user; `~/.ssh` files must be owned by the user.
3. **Key** (the first copy triggers the browser/OTP login, so the user runs it):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_fep -C fep
   ssh-copy-id -i ~/.ssh/id_ed25519_fep.pub fep
   ```
4. **Verify**: done when `ssh -o BatchMode=yes fep hostname` prints a `fep*.grid.pub.ro` host and `ssh fep 'srun -p haswell -t 00:02:00 hostname'` prints a compute-node name.
