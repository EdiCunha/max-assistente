#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MAX Agente Local — Ponte segura entre a MAX na nuvem e este computador.

Corre os 3 pontos necessarios para a MAX acessar software e hardware locais:
1) Integracao via API local real (acoes de sistema, janelas, apps, arquivos, audio, video, tela etc.).
2) Permissao de execucao controlada (niveis de risco, sandbox de pastas, timeout, anti-catastrofe e log local).
3) Rede e seguranca bidirecional (conexao HTTPS/TLS de saida — nao abre portas no roteador/firewall —
   autenticacao por token exclusivo do dispositivo, armazenado com permissao 600).

Uso rapido (Linux):
  python3 agente_max.py --servidor https://max-assistente.onrender.com --parear CODIGO
  python3 agente_max.py                       # roda usando o pareamento salvo
  python3 agente_max.py --parear CODIGO --instalar   # instala servico do usuario (inicia com a sessao)

Nao requer pacotes pip: usa apenas a biblioteca padrao do Python 3 e ferramentas nativas do sistema.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import glob
import json
import os
import platform
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSAO_AGENTE = "1.0.0"
SERVIDOR_PADRAO = "__SERVIDOR_PADRAO__"  # substituido pelo backend no download; ou use --servidor / MAX_SERVIDOR

PASTA_CONFIG = Path(os.path.expanduser("~")) / ".max_agente"
ARQUIVO_CONFIG = PASTA_CONFIG / "config.json"
ARQUIVO_LOG = PASTA_CONFIG / "historico.log"
ARQUIVO_PASTAS_EXTRAS = PASTA_CONFIG / "pastas_liberadas.txt"

PASTA_CONFIG.mkdir(parents=True, exist_ok=True)
os.chmod(PASTA_CONFIG, 0o700)


# ============================================================================
# Utilitarios basicos
# ============================================================================

def agora_str() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_local(msg: str) -> None:
    try:
        with open(ARQUIVO_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{agora_str()}] {msg}\n")
    except Exception:
        pass


def ambiente_grafico() -> dict:
    env = dict(os.environ)
    if not env.get("DISPLAY"):
        env["DISPLAY"] = ":0"
    env.setdefault("XAUTHORITY", str(Path(os.path.expanduser("~")) / ".Xauthority"))
    env["LANG"] = "C.UTF-8"
    env["LC_ALL"] = "C.UTF-8"
    return env


def qual(candidatos) -> str | None:
    if isinstance(candidatos, str):
        candidatos = [candidatos]
    for c in candidatos:
        if not c:
            continue
        p = shutil.which(c)
        if p:
            return p
    return None


def rodar(args, timeout: int = 15, entrada: str | None = None) -> tuple[int, str, str]:
    try:
        p = subprocess.run(
            args,
            input=entrada,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env=ambiente_grafico(),
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except subprocess.TimeoutExpired:
        return -1, "", f"Tempo limite de {timeout}s excedido."
    except FileNotFoundError as e:
        return -2, "", f"Ferramenta nao encontrada: {e}"
    except Exception as e:
        return -3, "", str(e)


def http_post(servidor: str, caminho: str, dados: dict, token_agente: str | None = None, timeout: int = 75) -> dict:
    url = servidor.rstrip("/") + caminho
    corpo = json.dumps(dados, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"MaxAgenteLocal/{VERSAO_AGENTE}",
    }
    if token_agente:
        headers["X-Agent-Token"] = token_agente
    req = urllib.request.Request(url, data=corpo, headers=headers, method="POST")
    ctx = ssl.create_default_context()  # verificacao TLS sempre ativa
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        bruto = resp.read().decode("utf-8", errors="replace")
        return json.loads(bruto) if bruto.strip() else {}


# ============================================================================
# Leitura de hardware/sistema (Linux /proc e /sys + PulseAudio/PipeWire)
# ============================================================================

_cache_info = {"t": 0.0, "dados": {}}


def _cpu_percent() -> float | None:
    try:
        def ler():
            with open("/proc/stat", "r") as f:
                partes = f.readline().split()[1:]
            vals = [int(x) for x in partes]
            ocioso = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return total, ocioso
        t1, i1 = ler()
        time.sleep(0.15)
        t2, i2 = ler()
        dt = t2 - t1
        di = i2 - i1
        if dt > 0:
            return round(max(0.0, min(100.0, (1 - di / dt) * 100)), 1)
    except Exception:
        pass
    return None


def _memoria() -> dict:
    info = {}
    try:
        with open("/proc/meminfo", "r") as f:
            for linha in f:
                if ":" in linha:
                    k, v = linha.split(":", 1)
                    m = re.search(r"(\d+)", v)
                    if m:
                        info[k] = int(m.group(1)) / 1024.0  # MB
    except Exception:
        pass
    total = info.get("MemTotal", 0)
    disp = info.get("MemAvailable", info.get("MemFree", 0))
    usada = max(0.0, total - disp)
    pct = round(usada / total * 100, 1) if total else 0
    return {"total_mb": round(total), "usada_mb": round(usada), "percentual": pct}


def _bateria() -> dict:
    for d in sorted(glob.glob("/sys/class/power_supply/BAT*")):
        try:
            cap = int(Path(d, "capacity").read_text().strip())
            status = Path(d, "status").read_text().strip()
            return {"presente": True, "percentual": cap, "status": status, "carregando": status.lower() in ("charging", "full")}
        except Exception:
            continue
    return {"presente": False}


def _volume_atual() -> dict:
    pactl = qual("pactl")
    if pactl:
        rc, out, _ = rodar([pactl, "get-sink-volume", "@DEFAULT_SINK@"], timeout=4)
        if rc != 0 or not out:
            rc, out, _ = rodar([pactl, "list", "sinks"], timeout=4)
            m = re.search(r"Volume:\s*.*?(\d+)%", out, re.S)
            vol = int(m.group(1)) if m else None
        else:
            m = re.search(r"(\d+)%", out)
            vol = int(m.group(1)) if m else None
        _, mout, _ = rodar([pactl, "get-sink-mute", "@DEFAULT_SINK@"], timeout=4)
        mudo = "yes" in mout.lower()
        return {"volume": vol, "mudo": mudo}
    amixer = qual("amixer")
    if amixer:
        _, out, _ = rodar([amixer, "get", "Master"], timeout=4)
        m = re.search(r"\[(\d+)%\]", out)
        mudo = "[off]" in out
        return {"volume": int(m.group(1)) if m else None, "mudo": mudo}
    return {"volume": None, "mudo": False}


def _brilho_atual() -> float | None:
    light = qual("light")
    if light:
        rc, out, _ = rodar([light, "-G"], timeout=4)
        if rc == 0 and out:
            try:
                return round(float(out))
            except ValueError:
                pass
    xb = qual("xbacklight")
    if xb:
        rc, out, _ = rodar([xb, "-get"], timeout=4)
        if rc == 0 and out:
            try:
                return round(float(out))
            except ValueError:
                pass
    return None


def _temperatura_cpu() -> float | None:
    temps = []
    for f in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            v = int(Path(f).read_text().strip()) / 1000.0
            if 15 <= v <= 105:
                temps.append(v)
        except Exception:
            continue
    return round(max(temps), 1) if temps else None


def _ip_local() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1)
        s.connect(("1.1.1.1", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        try:
            _, out, _ = rodar(["hostname", "-I"], timeout=2)
            return out.split()[0] if out.split() else ""
        except Exception:
            return ""


def coletar_info(forcar: bool = False) -> dict:
    if not forcar and time.time() - _cache_info["t"] < 6 and _cache_info["dados"]:
        return _cache_info["dados"]
    dados = {
        "agente_versao": VERSAO_AGENTE,
        "hostname": socket.gethostname(),
        "sistema": f"{platform.system()} {platform.release()}",
        "usuario_sistema": os.environ.get("USER") or os.environ.get("USERNAME") or "",
        "python": platform.python_version(),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP") or ("X11" if os.environ.get("DISPLAY") else ""),
        "session_type": os.environ.get("XDG_SESSION_TYPE", "x11"),
    }
    try:
        with open("/proc/uptime") as f:
            up = float(f.read().split()[0])
        dados["uptime_min"] = round(up / 60, 1)
    except Exception:
        pass
    cpu = _cpu_percent()
    if cpu is not None:
        dados["cpu_percent"] = cpu
    dados["cpu_nucleos"] = os.cpu_count()
    dados["memoria"] = _memoria()
    try:
        du = shutil.disk_usage(os.path.expanduser("~"))
        dados["disco_home"] = {
            "total_gb": round(du.total / (1024**3), 1),
            "usado_gb": round(du.used / (1024**3), 1),
            "livre_gb": round(du.free / (1024**3), 1),
            "percentual": round(du.used / du.total * 100, 1),
        }
    except Exception:
        pass
    dados["bateria"] = _bateria()
    dados["volume"] = _volume_atual()
    dados["brilho"] = _brilho_atual()
    dados["temperatura_cpu_c"] = _temperatura_cpu()
    dados["ip_local"] = _ip_local()
    caps = []
    for nome, binario in [
        ("audio", "pactl"), ("brilho", "light"), ("janelas", "wmctrl"), ("teclado_mouse", "xdotool"),
        ("screenshot", "scrot"), ("notificacao", "notify-send"), ("ffmpeg", "ffmpeg"),
        ("camera", "ffmpeg"), ("wifi", "nmcli"), ("bluetooth", "bluetoothctl"),
    ]:
        if nome == "camera":
            if glob.glob("/dev/video*"):
                caps.append(nome)
        elif nome == "brilho":
            if qual(["light", "xbacklight"]):
                caps.append(nome)
        elif qual(binario):
            caps.append(nome)
    dados["capacidades"] = caps
    _cache_info["t"] = time.time()
    _cache_info["dados"] = dados
    return dados


# ============================================================================
# Sandbox de arquivos e filtro anti-catastrofe
# ============================================================================

PADROES_PROIBIDOS_COMANDO = [
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\s+(?:--no-preserve-root\s+)?/(?:\s|$|\*)", "apagar a raiz do sistema"),
    (r"\brm\s+-[a-zA-Z]*\s+/(?:etc|usr|bin|sbin|lib|boot|var|proc|sys)(?:\s|$)", "apagar diretorios criticos do sistema"),
    (r"\bmkfs\b", "formatar particao/disco"),
    (r"\bdd\b[^\n]*\bof=/dev/", "gravar diretamente em dispositivo de disco"),
    (r"\bof=/dev/(sd|nvme|hd|vd)", "gravar diretamente em dispositivo de disco"),
    (r":\(\)\s*\{\s*:\|\:&?\s*\}", "fork bomb"),
    (r"\bchmod\s+-R\s+777\s+/\s*$", "alterar permissoes da raiz recursivamente"),
    (r"\b(shutdown|poweroff|reboot|halt)\b", "desligar/reiniciar por comando bruto (use a acao energia, que e segura e avisada)"),
    (r"\b(mkfs|wipefs)\b", "destruir sistema de arquivos"),
    (r"/etc/shadow|/etc/gshadow", "acessar hashes de senhas do sistema"),
]

PASTAS_RAIZ_ESCRITA_PROIBIDA = [
    "/etc", "/usr", "/boot", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/sys", "/dev", "/var/lib", "/root",
]


def _pastas_extras() -> list[Path]:
    out = []
    try:
        if ARQUIVO_PASTAS_EXTRAS.exists():
            for linha in ARQUIVO_PASTAS_EXTRAS.read_text(encoding="utf-8").splitlines():
                linha = linha.strip()
                if linha and not linha.startswith("#"):
                    out.append(Path(os.path.expanduser(linha)).resolve())
    except Exception:
        pass
    return out


def _caminho_tem_proibicao_leitura(p: Path) -> str | None:
    s = str(p)
    partes = set(p.parts)
    if ".ssh" in partes or ".gnupg" in partes:
        return "Pasta de chaves/credenciais (.ssh/.gnupg) protegida pelo agente."
    if str(p.resolve()) == str(ARQUIVO_CONFIG.resolve()):
        return "O arquivo de credencial do proprio agente nao pode ser lido remotamente."
    if s in ("/etc/shadow", "/etc/gshadow", "/etc/sudoers"):
        return "Arquivo sensivel de autenticacao do sistema protegido."
    for term in (".pem", ".key", "id_rsa", "id_ed25519", "id_ecdsa"):
        if p.name.endswith(term) or p.name == term or p.name.startswith(term + "."):
            return f"Arquivo de chave privada ({p.name}) protegido."
    return None


def validar_caminho(caminho: str, escrita: bool = False) -> tuple[Path | None, str | None]:
    if not caminho or not str(caminho).strip():
        return None, "Informe o caminho do arquivo ou pasta."
    p = Path(os.path.expanduser(str(caminho).strip())).resolve()
    if escrita:
        s = str(p)
        home = Path.home().resolve()
        for raiz in PASTAS_RAIZ_ESCRITA_PROIBIDA:
            if s == raiz or s.startswith(raiz.rstrip("/") + "/"):
                # excecao apenas /var/tmp se pedido (evitamos por padrao)
                return None, f"Escrita bloqueada em diretorio protegido do sistema ({raiz})."
        # Bloqueio de persistencia oculta (autostart, shell rc, systemd, ssh, gnupg, config do agente)
        bloqueios_home = [
            ".ssh", ".gnupg", ".max_agente", ".bashrc", ".zshrc", ".profile", ".bash_profile", ".zprofile",
            ".xinitrc", ".xprofile", ".config/autostart", ".config/systemd", ".config/openbox",
            ".config/environment.d", ".config/crontab",
        ]
        try:
            rel = p.relative_to(home)
            rel_s = str(rel)
            for b in bloqueios_home:
                if rel_s == b or rel_s.startswith(b + "/"):
                    return None, f"Escrita bloqueada em configuracao sensivel/inicializacao ({b}) para proteger sua conta."
        except ValueError:
            pass
        permitidas = [home, Path("/tmp")] + _pastas_extras()
        if not any(p == r or r in p.parents for r in permitidas):
            return None, "Escrita permitida somente na sua pasta pessoal (home), em /tmp ou pastas adicionadas em ~/.max_agente/pastas_liberadas.txt."
    motivo = _caminho_tem_proibicao_leitura(p)
    if motivo:
        return None, motivo
    return p, None


def validar_comando_seguro(comando: str) -> str | None:
    if not comando or not comando.strip():
        return "Comando vazio."
    for padrao, motivo in PADROES_PROIBIDOS_COMANDO:
        if re.search(padrao, comando, re.IGNORECASE):
            return f"Comando bloqueado pela protecao anti-dano do agente ({motivo}). Nada foi executado."
    return None


# ============================================================================
# Catalogo de apps e mapeamentos Linux
# ============================================================================

APPS_CONHECIDOS = {
    "firefox": ["firefox"],
    "navegador": ["firefox", "google-chrome", "chromium", "chromium-browser", "brave"],
    "chrome": ["google-chrome", "google-chrome-stable", "chromium"],
    "chromium": ["chromium", "chromium-browser"],
    "arquivos": ["thunar", "nautilus", "dolphin", "nemo", "pcmanfm", "caja"],
    "pasta": ["thunar", "nautilus", "dolphin", "nemo", "pcmanfm"],
    "pastas": ["thunar", "nautilus", "dolphin", "nemo", "pcmanfm"],
    "calculadora": ["galculator", "gnome-calculator", "kcalc", "qalculate-gtk", "xcalc"],
    "terminal": ["xfce4-terminal", "kitty", "alacritty", "konsole", "gnome-terminal", "tilix", "xterm"],
    "editor": ["geany", "mousepad", "gedit", "kate", "xed", "featherpad", "leafpad"],
    "texto": ["geany", "mousepad", "gedit", "kate", "xed"],
    "bloco de notas": ["mousepad", "gedit", "xed", "kate", "geany"],
    "notas": ["mousepad", "gedit", "xed", "kate", "geany"],
    "vscode": ["code", "codium"],
    "code": ["code", "codium"],
    "codigo": ["code", "codium"],
    "libreoffice": ["libreoffice"],
    "word": ["libreoffice", "--writer"],
    "writer": ["libreoffice", "--writer"],
    "planilha": ["libreoffice", "--calc"],
    "libreoffice calc": ["libreoffice", "--calc"],
    "impress": ["libreoffice", "--impress"],
    "apresentacao": ["libreoffice", "--impress"],
    "pdf": ["atril", "okular", "evince", "xreader"],
    "leitor pdf": ["atril", "okular", "evince"],
    "vlc": ["vlc"],
    "video": ["vlc", "mpv"],
    "mp4": ["vlc", "mpv"],
    "mpv": ["mpv"],
    "spotify": ["spotify"],
    "musica": ["spotify", "rhythmbox", "clementine", "lollypop"],
    "gimp": ["gimp"],
    "imagem": ["gimp"],
    "imagens": ["gpicview", "eog", "ristretto", "feh"],
    "monitor": ["xfce4-taskmanager", "gnome-system-monitor", "ksysguard", "htop"],
    "monitor do sistema": ["xfce4-taskmanager", "gnome-system-monitor", "ksysguard"],
    "configuracoes": ["gnome-control-center", "xfce4-settings-manager", "systemsettings"],
    "configurações": ["gnome-control-center", "xfce4-settings-manager", "systemsettings"],
    "ajustes": ["gnome-control-center", "xfce4-settings-manager", "systemsettings"],
    "bluetooth": ["blueman-manager", "bluetooth-manager"],
    "rede": ["nm-connection-editor"],
    "wifi": ["nm-connection-editor"],
    "tela": ["arandr", "lxrandr", "gnome-control-center"],
    "discord": ["discord"],
    "telegram": ["telegram-desktop", "telegram"],
    "whatsapp": ["whatsapp-nativefier", "whatsapp-for-linux", "zapzap"],
    "obs": ["obs"],
    "opencode": ["opencode-desktop", "opencode"],
}

MAPA_TECLAS = {
    "ctrl": "Control_L", "control": "Control_L", "control_l": "Control_L",
    "alt": "Alt_L", "alt_l": "Alt_L",
    "shift": "Shift_L", "shift_l": "Shift_L",
    "super": "Super_L", "win": "Super_L", "windows": "Super_L", "super_l": "Super_L",
    "enter": "Return", "return": "Return",
    "esc": "Escape", "escape": "Escape",
    "tab": "Tab", "tabulacao": "Tab",
    "space": "space", "espaco": "space",
    "backspace": "BackSpace", "back_space": "BackSpace",
    "delete": "Delete", "del": "Delete",
    "up": "Up", "cima": "Up",
    "down": "Down", "baixo": "Down",
    "left": "Left", "esquerda": "Left",
    "right": "Right", "direita": "Right",
    "home": "Home", "end": "End",
    "pageup": "Prior", "page_up": "Prior", "prior": "Prior",
    "pagedown": "Next", "page_down": "Next", "next": "Next",
    "print": "Print", "printscreen": "Print", "menu": "Menu", "insert": "Insert",
}

TECLAS_X11_EXATAS = set(MAPA_TECLAS.values()) | {
    "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    "Prior", "Next",
}

APPS_WEB_FALLBACK = {
    "spotify": "https://open.spotify.com",
    "discord": "https://discord.com/app",
    "whatsapp": "https://web.whatsapp.com",
}


def _janela_id_por_alvo(alvo: str) -> str | None:
    wmctrl = qual("wmctrl")
    if wmctrl and alvo:
        rc, out, _ = rodar([wmctrl, "-l"], timeout=5)
        alvo_l = alvo.lower()
        if rc == 0:
            for linha in out.splitlines():
                partes = linha.split(None, 3)
                if len(partes) >= 4 and alvo_l in partes[3].lower():
                    return partes[0]
    xdotool = qual("xdotool")
    if xdotool and alvo:
        rc, out, _ = rodar([xdotool, "search", "--name", alvo], timeout=5)
        if rc == 0 and out.split():
            return out.split()[0]
    return None


# ============================================================================
# Acoes executadas no PC local
# Cada funcao devolve dict(sucesso=bool, saida=str, dados=dict|None, anexo_base64=str|None, anexo_tipo=str|None)
# ============================================================================

def _ok(saida: str, dados: dict | None = None, anexo_b64: str | None = None, anexo_tipo: str | None = None) -> dict:
    r = {"sucesso": True, "saida": saida}
    if dados is not None:
        r["dados"] = dados
    if anexo_b64:
        r["anexo_base64"] = anexo_b64
        r["anexo_tipo"] = anexo_tipo or "image/jpeg"
    return r


def _err(erro: str) -> dict:
    return {"sucesso": False, "saida": erro, "erro": erro}


def ac_info_sistema(p: dict) -> dict:
    d = coletar_info(forcar=True)
    mem = d.get("memoria", {})
    bat = d.get("bateria", {})
    vol = d.get("volume", {})
    dk = d.get("disco_home", {})
    partes = [
        f"Computador {d.get('hostname')} ({d.get('sistema')}).",
        f"CPU em {d.get('cpu_percent', '?')}% ({d.get('cpu_nucleos')} nucleos).",
        f"Memoria RAM em {mem.get('percentual', '?')}% ({mem.get('usada_mb', 0)} MB de {mem.get('total_mb', 0)} MB).",
        f"Disco livre: {dk.get('livre_gb', '?')} GB de {dk.get('total_gb', '?')} GB.",
    ]
    if bat.get("presente"):
        partes.append(f"Bateria em {bat.get('percentual')}% ({bat.get('status')}).")
    if vol.get("volume") is not None:
        partes.append(f"Volume do som em {vol.get('volume')}%" + (" (mudo)." if vol.get("mudo") else "."))
    if d.get("brilho") is not None:
        partes.append(f"Brilho em {d.get('brilho')}%.")
    if d.get("temperatura_cpu_c"):
        partes.append(f"Temperatura da CPU em {d['temperatura_cpu_c']}°C.")
    partes.append(f"IP local: {d.get('ip_local') or 'desconhecido'}.")
    return _ok(" ".join(partes), dados=d)


def ac_bateria(p: dict) -> dict:
    b = _bateria()
    if not b.get("presente"):
        return _ok("Nao ha bateria detectada neste computador (provavelmente um PC desktop ligado na tomada).", dados=b)
    est = "carregando" if b.get("carregando") else ("carga completa" if b.get("status", "").lower() == "full" else "em uso")
    return _ok(f"A bateria esta em {b['percentual']}% e {est}.", dados=b)


def ac_rede(p: dict) -> dict:
    d = {"ip_local": _ip_local()}
    trechos = [f"IP local: {d['ip_local'] or 'indisponivel'}."]
    nmcli = qual("nmcli")
    if nmcli:
        rc, out, _ = rodar([nmcli, "-t", "-f", "DEVICE,TYPE,STATE,CONNECTION", "device"], timeout=6)
        if rc == 0 and out:
            interfaces = []
            for linha in out.splitlines():
                partes = linha.split(":")
                if len(partes) >= 4 and partes[2] != "unavailable":
                    interfaces.append({"dispositivo": partes[0], "tipo": partes[1], "estado": partes[2], "conexao": partes[3]})
            d["interfaces"] = interfaces
            for it in interfaces:
                if it["tipo"] in ("wifi", "ethernet"):
                    trechos.append(f"{it['dispositivo']} ({it['tipo']}): {it['estado']}" + (f" em {it['conexao']}." if it["conexao"] != "--" else "."))
    if not trechos[1:]:
        trechos.append("Verifiquei a conexao de rede local.")
    return _ok(" ".join(trechos), dados=d)


def ac_volume(p: dict) -> dict:
    op = str(p.get("operacao") or "obter").lower().strip()
    valor = p.get("valor")
    if isinstance(valor, str):
        m = re.search(r"-?\d+", valor)
        valor = int(m.group(0)) if m else None
    pactl = qual("pactl")
    if pactl:
        if op in ("mudo", "mute", "silenciar", "alternar_mudo", "toggle_mute"):
            alvo = "1" if op in ("mudo", "mute", "silenciar") and valor is None else "toggle"
            if isinstance(valor, (int, float)):
                alvo = "1" if valor else "0"
            rodar([pactl, "set-sink-mute", "@DEFAULT_SINK@", alvo], timeout=5)
        elif op in ("aumentar", "up", "mais", "+"):
            passo = int(valor) if valor is not None else 10
            passo = max(1, min(50, passo))
            atual = _volume_atual().get("volume") or 0
            novo = min(100, atual + passo)
            rodar([pactl, "set-sink-volume", "@DEFAULT_SINK@", f"{novo}%"], timeout=5)
        elif op in ("diminuir", "down", "baixar", "menos", "-"):
            passo = int(valor) if valor is not None else 10
            passo = max(1, min(50, passo))
            atual = _volume_atual().get("volume") or 0
            novo = max(0, atual - passo)
            rodar([pactl, "set-sink-volume", "@DEFAULT_SINK@", f"{novo}%"], timeout=5)
        elif op in ("definir", "set", "colocar") or valor is not None:
            if valor is None:
                return _err("Informe o valor do volume (0 a 100).")
            v = max(0, min(100, int(valor)))
            rodar([pactl, "set-sink-volume", "@DEFAULT_SINK@", f"{v}%"], timeout=5)
            if p.get("desmutar", True) and v > 0:
                rodar([pactl, "set-sink-mute", "@DEFAULT_SINK@", "0"], timeout=5)
        # se mudo desligar explicitamente
        if p.get("mudo") is False:
            rodar([pactl, "set-sink-mute", "@DEFAULT_SINK@", "0"], timeout=5)
    else:
        amixer = qual("amixer")
        if not amixer:
            return _err("Nem 'pactl' nem 'amixer' foram encontrados para controlar o som do PC.")
        if valor is not None and op not in ("mudo",):
            rodar([amixer, "set", "Master", f"{max(0, min(100, int(valor)))}%"], timeout=5)
        elif op in ("aumentar", "up"):
            rodar([amixer, "set", "Master", f"{int(valor or 10)}%+"], timeout=5)
        elif op in ("diminuir", "down"):
            rodar([amixer, "set", "Master", f"{int(valor or 10)}%-"], timeout=5)
        elif op in ("mudo", "alternar_mudo", "mute"):
            rodar([amixer, "set", "Master", "toggle"], timeout=5)
    _cache_info["t"] = 0
    v = _volume_atual()
    if v.get("volume") is not None:
        return _ok(f"Som do computador em {v['volume']}%" + (" e sem mudo." if not v["mudo"] else " (no mudo)."), dados=v)
    return _ok("Comando de volume enviado ao sistema de audio.", dados=v)


def ac_brilho(p: dict) -> dict:
    op = str(p.get("operacao") or "obter").lower().strip()
    valor = p.get("valor")
    if isinstance(valor, str):
        m = re.search(r"\d+", valor)
        valor = int(m.group(0)) if m else None
    light = qual("light")
    xb = qual("xbacklight")
    if not light and not xb:
        return _err("Controle de brilho indisponivel: instale 'light' ou 'xbacklight' (nem todo monitor desktop externo aceita brilho por software).")
    if valor is not None or op in ("aumentar", "diminuir"):
        if op == "aumentar" and valor is None:
            valor = (_brilho_atual() or 50) + 10
        elif op == "diminuir" and valor is None:
            valor = (_brilho_atual() or 50) - 10
        v = max(3, min(100, int(valor)))
        if light:
            rodar([light, "-S", str(v)], timeout=5)
        else:
            rodar([xb, str(v)], timeout=5)
        time.sleep(0.2)
        atual = _brilho_atual()
        return _ok(f"Brilho da tela ajustado para {v}%" + (f" (leitura atual: {atual}%)." if atual is not None else "."), dados={"brilho": atual or v})
    atual = _brilho_atual()
    if atual is None:
        return _err("Nao consegui ler o nivel de brilho atual.")
    return _ok(f"O brilho da tela esta em {round(atual)}%.", dados={"brilho": atual})


def ac_abrir_app(p: dict) -> dict:
    nome = str(p.get("nome") or p.get("app") or p.get("comando") or "").strip().lower()
    extra = str(p.get("argumentos") or "").strip()
    if not nome:
        return _err("Informe qual programa abrir.")
    candidatos = None
    for chave, lista in APPS_CONHECIDOS.items():
        if chave in nome or nome in chave:
            candidatos = lista
            break
    if candidatos is None:
        # comando direto (so o primeiro token executavel; argumentos extras vao separados)
        tokens = nome.split()
        candidatos = [tokens[0]]
    candidatos_bin = [c for c in candidatos if not str(c).startswith("-")]
    flags_internas = [c for c in candidatos if str(c).startswith("-")]
    exe = qual(candidatos_bin)
    if not exe:
        # Fallback amigavel: abre a versao web oficial quando aplicavel
        for chave_fb, url_fb in APPS_WEB_FALLBACK.items():
            if chave_fb in nome:
                opener = qual("xdg-open")
                if opener:
                    subprocess.Popen([opener, url_fb], env=ambiente_grafico(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                    return _ok(f"{nome.capitalize()} nao esta instalado como aplicativo, entao abri a versao web oficial ({url_fb}) no navegador.")
        return _err(f"Nao encontrei o aplicativo '{nome}' instalado neste computador.")
    args = [exe] + flags_internas
    if extra:
        import shlex
        args.extend(shlex.split(extra))
    try:
        subprocess.Popen(args, env=ambiente_grafico(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(0.4)
        return _ok(f"Abri {p.get('nome') or nome} no computador (executavel: {Path(exe).name}).", dados={"executavel": exe})
    except Exception as e:
        return _err(f"Falha ao abrir {nome}: {e}")


def ac_abrir_url(p: dict) -> dict:
    url = str(p.get("url") or p.get("endereco") or p.get("caminho") or "").strip()
    if not url:
        return _err("Informe o endereco (URL) do site ou caminho a abrir.")
    # Caminho local de pasta/arquivo existente: abre com o aplicativo padrao (xdg-open)
    if url.startswith(("/", "~")):
        cam, erro = validar_caminho(url, escrita=False)
        if erro:
            return _err(erro)
        if not cam.exists():
            return _err(f"Caminho local nao encontrado: {cam}")
        opener_local = qual("xdg-open")
        if not opener_local:
            return _err("xdg-open nao instalado.")
        subprocess.Popen([opener_local, str(cam)], env=ambiente_grafico(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        tipo_local = "pasta" if cam.is_dir() else "arquivo"
        return _ok(f"Abri a {tipo_local} {cam} no PC.")
    if not re.match(r"^https?://", url, re.IGNORECASE):
        if re.match(r"^[\w.-]+\.[a-z]{2,}(/.*)?$", url, re.IGNORECASE):
            url = "https://" + url
        else:
            return _err("Endereco invalido. Use um endereco como https://exemplo.com.")
    opener = qual("xdg-open") or qual("firefox") or qual("google-chrome")
    if not opener:
        return _err("Nao encontrei navegador ou xdg-open para abrir o site.")
    try:
        subprocess.Popen([opener, url], env=ambiente_grafico(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return _ok(f"Abri o site {url} no navegador do computador.", dados={"url": url})
    except Exception as e:
        return _err(f"Nao consegui abrir a URL: {e}")


def ac_digitar_texto(p: dict) -> dict:
    texto = str(p.get("texto") or "")
    if not texto:
        return _err("Informe o texto a digitar.")
    xdotool = qual("xdotool")
    if not xdotool:
        return _err("Ferramenta 'xdotool' nao instalada (necessaria para digitar automaticamente no Linux).")
    if p.get("focar"):
        wid = _janela_id_por_alvo(str(p["focar"]))
        if wid:
            rodar([xdotool, "windowactivate", "--sync", wid], timeout=5)
            time.sleep(0.3)
    # Com acentos/caracteres especiais, clipboard + ctrl+v e 100% fiel ao layout do teclado
    xclip = qual("xclip")
    nao_ascii = any(ord(c) > 127 for c in texto)
    if xclip and (nao_ascii or len(texto) > 40):
        try:
            # stdout/stderr em DEVNULL evita deadlock com o fork do xclip que fica servindo a area de transferencia
            pclip = subprocess.run(
                [xclip, "-selection", "clipboard"],
                input=texto, text=True,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=5, env=ambiente_grafico(),
            )
            rc = pclip.returncode
        except Exception:
            rc = -1
        if rc == 0:
            time.sleep(0.2)
            rodar([xdotool, "key", "--clearmodifiers", "ctrl+v"], timeout=5)
            if p.get("enter"):
                time.sleep(0.2)
                rodar([xdotool, "key", "--clearmodifiers", "Return"], timeout=5)
            return _ok(f"Texto ({len(texto)} caracteres) digitado no campo focado do PC" + (" com Enter." if p.get("enter") else "."))
    cmd = [xdotool, "type", "--clearmodifiers", "--delay", "22", "--", texto]
    rc, _, err = rodar(cmd, timeout=20)
    if rc != 0:
        return _err(f"Falha ao digitar: {err}")
    if p.get("enter"):
        rodar([xdotool, "key", "--clearmodifiers", "Return"], timeout=5)
    return _ok(f"Digitei o texto ({len(texto)} caracteres) na janela ativa do PC" + (" e pressionei Enter." if p.get("enter") else "."))


def ac_tecla(p: dict) -> dict:
    xdotool = qual("xdotool")
    if not xdotool:
        return _err("Ferramenta 'xdotool' nao instalada.")
    comb = str(p.get("teclas") or p.get("atalho") or p.get("tecla") or "").strip()
    if not comb:
        return _err("Informe a tecla ou atalho (ex.: ctrl+c, alt+Tab, XF86AudioPlay).")
    tokens_brutos = re.findall(r"[A-Za-z0-9_]+", comb)
    if len(tokens_brutos) > 1:
        tokens_brutos = [t for t in tokens_brutos if t.lower() not in ("mais", "e")]
    partes = [t.lower() for t in tokens_brutos]
    if not partes:
        return _err("Informe a tecla ou atalho (ex.: ctrl+c, alt+Tab, XF86AudioPlay).")
    validas = []
    for k in partes:
        if k.startswith("xf86"):
            cand = k
            mapa_xf86 = {
                "xf86audioplay": "XF86AudioPlay", "xf86audionext": "XF86AudioNext", "xf86audioprev": "XF86AudioPrev",
                "xf86audiostop": "XF86AudioStop", "xf86audioraisevolume": "XF86AudioRaiseVolume",
                "xf86audiolowervolume": "XF86AudioLowerVolume", "xf86audiomute": "XF86AudioMute",
                "xf86monbrightnessup": "XF86MonBrightnessUp", "xf86monbrightnessdown": "XF86MonBrightnessDown",
            }
            nome_tecla = mapa_xf86.get(cand)
            if not nome_tecla:
                return _err(f"Tecla multimidia '{k}' nao reconhecida.")
            validas.append(nome_tecla)
            continue
        if k in MAPA_TECLAS:
            validas.append(MAPA_TECLAS[k])
            continue
        if re.fullmatch(r"f([1-9]|1[0-2])", k):
            validas.append(k.upper())
            continue
        if len(k) == 1 and k.isalnum():
            validas.append(k)
            continue
        # Keysym canonico com primeira letra maiuscula (ex.: Return, Escape, Tab, Print)
        for chave_canon, valor_canon in MAPA_TECLAS.items():
            if valor_canon.lower() == k:
                validas.append(valor_canon)
                break
        else:
            return _err(f"Tecla '{k}' nao permitida pelo filtro de seguranca do agente.")
    # xdotool exige "+" para manter modificadores pressionados simultaneamente (ex.: Control_L+c)
    chord = "+".join(validas)
    rc, _, err = rodar([xdotool, "key", "--clearmodifiers", chord], timeout=5)
    if rc != 0:
        return _err(f"Nao consegui enviar a tecla: {err}")
    return _ok(f"Atalho '{comb}' enviado ao PC ({chord}).")


def ac_mouse(p: dict) -> dict:
    xdotool = qual("xdotool")
    if not xdotool:
        return _err("Ferramenta 'xdotool' nao instalada.")
    op = str(p.get("operacao") or "clicar").lower().strip()
    try:
        x = int(p["x"]) if p.get("x") is not None else None
        y = int(p["y"]) if p.get("y") is not None else None
    except Exception:
        return _err("Coordenadas x/y invalidas.")
    if x is not None and y is not None:
        rodar([xdotool, "mousemove", str(x), str(y)], timeout=5)
    if op in ("mover", "mover_mouse"):
        if x is None or y is None:
            return _err("Para mover o mouse informe x e y.")
        return _ok(f"Mouse movido para ({x}, {y}).")
    if op in ("duplo", "duplo_clique", "double"):
        rodar([xdotool, "click", "--repeat", "2", "--delay", "120", "1"], timeout=5)
        return _ok("Duplo clique realizado no PC.")
    if op in ("direito", "botao_direito", "right"):
        rodar([xdotool, "click", "3"], timeout=5)
        return _ok("Clique direito realizado no PC.")
    if op in ("scroll_cima", "subir"):
        rodar([xdotool, "click", "--repeat", str(int(p.get("vezes") or 3)), "4"], timeout=5)
        return _ok("Rolei a tela para cima.")
    if op in ("scroll_baixo", "descer"):
        rodar([xdotool, "click", "--repeat", str(int(p.get("vezes") or 3)), "5"], timeout=5)
        return _ok("Rolei a tela para baixo.")
    rodar([xdotool, "click", "1"], timeout=5)
    return _ok("Clique realizado" + (f" em ({x}, {y})." if x is not None and y is not None else " na posicao atual do cursor."))


def ac_janelas(p: dict) -> dict:
    wmctrl = qual("wmctrl")
    if not wmctrl:
        return _err("Ferramenta 'wmctrl' nao instalada.")
    rc, out, err = rodar([wmctrl, "-l"], timeout=5)
    if rc != 0:
        return _err(f"Nao consegui listar janelas: {err}")
    janelas = []
    linhas = []
    for linha in out.splitlines():
        partes = linha.split(None, 3)
        if len(partes) >= 4:
            titulo = partes[3].strip()
            janelas.append({"id": partes[0], "titulo": titulo})
            linhas.append(titulo[:90])
    saida = "Nenhuma janela aberta." if not linhas else f"Janelas abertas ({len(linhas)}): " + "; ".join(linhas[:20]) + ("..." if len(linhas) > 20 else "")
    return _ok(saida, dados={"janelas": janelas})


def ac_janela_acao(p: dict) -> dict:
    op = str(p.get("operacao") or "focar").lower().strip()
    alvo = str(p.get("alvo") or p.get("titulo") or p.get("nome") or "").strip()
    wmctrl = qual("wmctrl")
    xdotool = qual("xdotool")
    if not wmctrl and not xdotool:
        return _err("wmctrl/xdotool indisponiveis.")
    if op == "minimizar_todas" or (not alvo and op == "minimizar" and p.get("todas")):
        if not (wmctrl and xdotool):
            return _err("wmctrl e xdotool sao necessarios para minimizar todas.")
        _, out, _ = rodar([wmctrl, "-l"], timeout=5)
        n = 0
        for linha in out.splitlines():
            partes = linha.split(None, 3)
            if len(partes) >= 4:
                rodar([xdotool, "windowminimize", partes[0]], timeout=4)
                n += 1
        return _ok(f"Minimizei {n} janela(s) abertas no PC.")
    if not alvo:
        return _err("Informe o nome (parte do titulo) da janela.")
    wid = _janela_id_por_alvo(alvo)
    if not wid:
        return _err(f"Nao encontrei janela aberta com '{alvo}' no titulo.")
    if op == "focar":
        rodar([wmctrl, "-i", "-a", wid], timeout=5) if wmctrl else rodar([xdotool, "windowactivate", wid], timeout=5)
        return _ok(f"Janela '{alvo}' trazida para a frente.")
    if op == "minimizar":
        rodar([xdotool, "windowminimize", wid], timeout=5)
        return _ok(f"Janela '{alvo}' minimizada.")
    if op == "maximizar":
        if wmctrl:
            rodar([wmctrl, "-i", "-r", wid, "-b", "add,maximized_vert,maximized_horz"], timeout=5)
        return _ok(f"Janela '{alvo}' maximizada.")
    if op in ("restaurar", "normalizar"):
        if wmctrl:
            rodar([wmctrl, "-i", "-r", wid, "-b", "remove,maximized_vert,maximized_horz"], timeout=5)
        rodar([xdotool, "windowmap", wid], timeout=5)
        return _ok(f"Janela '{alvo}' restaurada.")
    if op == "fechar":
        rodar([wmctrl, "-i", "-c", wid], timeout=5)
        return _ok(f"Solicitacao de fechamento enviada a janela '{alvo}' (se houver dados nao salvos, o programa pergunta antes).")
    return _err(f"Operacao de janela desconhecida: {op}")


def ac_fechar_app(p: dict) -> dict:
    nome = str(p.get("nome") or p.get("alvo") or "").strip()
    if not nome:
        return _err("Informe qual aplicativo/janela fechar.")
    return ac_janela_acao({"operacao": "fechar", "alvo": nome})


def ac_processos(p: dict) -> dict:
    rc, out, err = rodar(["ps", "-eo", "pid,pcpu,pmem,comm", "--sort=-pcpu"], timeout=6)
    if rc != 0:
        return _err(f"Erro ao listar processos: {err}")
    linhas = out.splitlines()[1:][:20]
    procs = []
    for l in linhas:
        partes = l.split(None, 3)
        if len(partes) == 4:
            procs.append({"pid": int(partes[0]), "cpu": float(partes[1]), "mem": float(partes[2]), "nome": partes[3]})
    texto = "Processos que mais usam CPU: " + "; ".join(f"{x['nome']} (PID {x['pid']}, CPU {x['cpu']}%, RAM {x['mem']}%)" for x in procs[:10])
    return _ok(texto, dados={"processos": procs})


def ac_encerrar_processo(p: dict) -> dict:
    pid = p.get("pid")
    nome = str(p.get("nome") or "").strip()
    pids = []
    if pid is not None:
        try:
            pids = [int(pid)]
        except Exception:
            return _err("PID invalido.")
    elif nome:
        rc, out, _ = rodar(["pgrep", "-x", nome], timeout=5)
        if rc == 0 and out:
            pids = [int(x) for x in out.split() if x.isdigit()]
    if not pids:
        return _err(f"Nenhum processo encontrado com {('PID ' + str(pid)) if pid else ('nome ' + nome)}.")
    encerrados = []
    protegidos = {1, os.getpid(), os.getppid()}
    import signal as _sig
    for pr in pids[:10]:
        if pr in protegidos or pr < 2:
            continue
        try:
            os.kill(pr, _sig.SIGTERM)
            encerrados.append(pr)
        except Exception as e:
            return _err(f"Falha ao encerrar PID {pr}: {e}")
    return _ok(f"Enviei sinal de encerramento (SIGTERM, permitindo fechar com seguranca) para {len(encerrados)} processo(s): {encerrados}.")


def ac_listar_diretorio(p: dict) -> dict:
    alvo = str(p.get("caminho") or p.get("diretorio") or p.get("pasta") or str(Path.home()))
    cam, erro = validar_caminho(alvo, escrita=False)
    if erro:
        return _err(erro)
    if not cam.exists():
        return _err(f"Pasta nao encontrada: {cam}")
    if not cam.is_dir():
        return _err(f"Nao e uma pasta: {cam}")
    try:
        itens = sorted(cam.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
        lista = []
        for it in itens[:200]:
            try:
                tamanho = it.stat().st_size if it.is_file() else None
            except Exception:
                tamanho = None
            lista.append({"nome": it.name, "tipo": "pasta" if it.is_dir() else "arquivo", "tamanho_bytes": tamanho})
        resumo = ", ".join(f"{i['nome']}{'/' if i['tipo'] == 'pasta' else ''}" for i in lista[:40])
        mais = f" (e mais {len(lista) - 40} itens)" if len(lista) > 40 else ""
        return _ok(f"Pasta {cam} tem {len(itens)} item(ns) exibido(s): {resumo}{mais}" if lista else f"Pasta {cam} esta vazia.", dados={"caminho": str(cam), "itens": lista, "total_exibido": len(lista)})
    except PermissionError:
        return _err(f"Sem permissao do Linux para listar {cam}.")


def ac_ler_arquivo(p: dict) -> dict:
    alvo = str(p.get("caminho") or p.get("arquivo") or p.get("path") or "")
    cam, erro = validar_caminho(alvo, escrita=False)
    if erro:
        return _err(erro)
    if not cam.exists() or not cam.is_file():
        return _err(f"Arquivo nao encontrado: {cam}")
    try:
        tam = cam.stat().st_size
        if tam > 2 * 1024 * 1024:
            return _err(f"Arquivo muito grande ({tam // 1024} KB). Limite de leitura direta: 2 MB.")
        conteudo = cam.read_text(encoding="utf-8", errors="replace")
        max_chars = min(20000, max(500, int(p.get("max_chars") or 12000)))
        trecho = conteudo[:max_chars]
        extra = f"\n\n[... arquivo truncado: mostrando {len(trecho)} de {len(conteudo)} caracteres ...]" if len(conteudo) > max_chars else ""
        return _ok(f"Conteudo de {cam} ({tam} bytes):\n{trecho}{extra}", dados={"caminho": str(cam), "tamanho_bytes": tam, "conteudo": trecho})
    except Exception as e:
        return _err(f"Nao consegui ler o arquivo: {e}")


def ac_escrever_arquivo(p: dict) -> dict:
    alvo = str(p.get("caminho") or p.get("arquivo") or "")
    conteudo = str(p.get("conteudo") or "")
    cam, erro = validar_caminho(alvo, escrita=True)
    if erro:
        return _err(erro)
    try:
        cam.parent.mkdir(parents=True, exist_ok=True)
        if p.get("anexar"):
            with open(cam, "a", encoding="utf-8") as f:
                f.write(conteudo)
        else:
            cam.write_text(conteudo, encoding="utf-8")
        return _ok(f"Arquivo {cam} salvo com sucesso ({len(conteudo)} caracteres).")
    except Exception as e:
        return _err(f"Erro ao escrever arquivo: {e}")


def ac_procurar_arquivo(p: dict) -> dict:
    termo = str(p.get("termo") or p.get("nome") or p.get("busca") or "").strip().lower()
    pasta = str(p.get("pasta") or p.get("caminho") or str(Path.home()))
    cam, erro = validar_caminho(pasta, escrita=False)
    if erro:
        return _err(erro)
    if not termo:
        return _err("Informe o nome (ou parte do nome) do arquivo para procurar.")
    encontrados = []
    inicio = time.time()
    podar = {".git", "node_modules", "__pycache__", ".cache", "venv", ".venv", ".mozilla", ".ssh", ".gnupg", "venv"}
    try:
        for raiz, dirs, files in os.walk(cam):
            if time.time() - inicio > 8 or len(encontrados) >= 40:
                break
            dirs[:] = [d for d in dirs if d not in podar]
            for nome in files + dirs:
                if termo in nome.lower():
                    encontrados.append(str(Path(raiz) / nome))
                    if len(encontrados) >= 40:
                        break
    except Exception:
        pass
    if not encontrados:
        return _ok(f"Nao encontrei arquivos com '{termo}' em {cam} (busca limitada a 8s).", dados={"resultados": []})
    return _ok(f"Encontrei {len(encontrados)} resultado(s) para '{termo}' em {cam}:\n" + "\n".join(encontrados[:25]), dados={"resultados": encontrados})


def ac_executar_comando(p: dict) -> dict:
    comando = str(p.get("comando") or p.get("cmd") or "").strip()
    motivo = validar_comando_seguro(comando)
    if motivo:
        return _err(motivo)
    timeout = min(30, max(2, int(p.get("timeout") or 15)))
    rc, out, err = rodar(["/bin/bash", "--noprofile", "--norc", "-c", comando], timeout=timeout)
    out_t = out[:8000] + ("\n...[stdout truncado]..." if len(out) > 8000 else "")
    err_t = err[:3000] + ("\n...[stderr truncado]..." if len(err) > 3000 else "")
    texto = f"Comando executado (codigo de saida {rc})."
    if out_t:
        texto += f"\nSaida:\n{out_t}"
    if err_t:
        texto += f"\nErros/avisos:\n{err_t}"
    return {"sucesso": rc == 0, "saida": texto, "erro": err_t if rc != 0 else None, "dados": {"codigo_saida": rc, "stdout": out_t, "stderr": err_t}}


def ac_print_tela(p: dict) -> dict:
    tmpdir = tempfile.mkdtemp(prefix="max_print_")
    png = os.path.join(tmpdir, "tela.png")
    jpg = os.path.join(tmpdir, "tela.jpg")
    try:
        rc, _, err = 1, "", ""
        scrot = qual("scrot")
        imp = qual("import")
        ffmpeg = qual("ffmpeg")
        if scrot:
            rc, _, err = rodar([scrot, "-o", png], timeout=15)
        if (rc != 0 or not os.path.exists(png)) and imp:
            rc, _, err = rodar([imp, "-window", "root", png], timeout=15)
        if (rc != 0 or not os.path.exists(png)) and ffmpeg:
            rc, _, err = rodar([ffmpeg, "-y", "-f", "x11grab", "-video_size", "1920x1080", "-i", os.environ.get("DISPLAY", ":0"), "-frames:v", "1", png], timeout=15)
        if not os.path.exists(png):
            return _err(f"Nao consegui capturar a tela ({err or 'nenhuma ferramenta de screenshot funcionou'}).")
        # Converte/comprime para JPEG leve para envio rapido na rede
        if ffmpeg:
            rodar([ffmpeg, "-y", "-i", png, "-vf", "scale='min(1280,iw)':-2", "-q:v", "4", jpg], timeout=15)
        caminho_final = jpg if os.path.exists(jpg) else png
        b64 = base64.b64encode(Path(caminho_final).read_bytes()).decode("ascii")
        mime = "image/jpeg" if caminho_final == jpg else "image/png"
        return _ok("Captura de tela do computador feita agora.", anexo_b64=b64, anexo_tipo=mime)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ac_capturar_camera(p: dict) -> dict:
    devs = sorted(glob.glob("/dev/video*"))
    ffmpeg = qual("ffmpeg")
    if not ffmpeg:
        return _err("ffmpeg nao instalado para capturar da webcam.")
    if not devs:
        return _err("Nenhuma camera encontrada neste computador (nenhum dispositivo /dev/video* presente).")
    tmpdir = tempfile.mkdtemp(prefix="max_cam_")
    jpg = os.path.join(tmpdir, "cam.jpg")
    try:
        ultimo_err = ""
        for dev in devs[:2]:
            rc, _, err = rodar([ffmpeg, "-y", "-f", "video4linux2", "-i", dev, "-frames:v", "1", "-q:v", "4", jpg], timeout=12)
            ultimo_err = err
            if os.path.exists(jpg) and os.path.getsize(jpg) > 1000:
                b64 = base64.b64encode(Path(jpg).read_bytes()).decode("ascii")
                return _ok(f"Foto capturada pela camera {dev}.", anexo_b64=b64, anexo_tipo="image/jpeg")
        return _err(f"A camera foi detectada ({devs[0]}), mas nao consegui capturar imagem: {ultimo_err[-200:]}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ac_notificar(p: dict) -> dict:
    titulo = str(p.get("titulo") or "MAX Assistente")[:80]
    msg = str(p.get("mensagem") or p.get("texto") or "Notificacao da MAX")[:400]
    ns = qual("notify-send")
    if not ns:
        return _err("notify-send nao instalado.")
    rc, _, err = rodar([ns, "-a", "MAX", "-u", "normal", titulo, msg], timeout=5)
    if rc != 0:
        return _err(f"Falha ao notificar: {err}")
    return _ok(f"Notificacao exibida na tela do PC: {titulo} — {msg}")


def ac_midia(p: dict) -> dict:
    op = str(p.get("operacao") or "play_pause").lower().strip()
    mapa = {
        "play_pause": ("XF86AudioPlay", "pause"), "tocar": ("XF86AudioPlay", "play"), "play": ("XF86AudioPlay", "play"),
        "pausar": ("XF86AudioPlay", "pause"), "pause": ("XF86AudioPlay", "pause"),
        "proxima": ("XF86AudioNext", "next"), "pular": ("XF86AudioNext", "next"),
        "anterior": ("XF86AudioPrev", "previous"), "voltar": ("XF86AudioPrev", "previous"),
        "parar": ("XF86AudioStop", "stop"), "stop": ("XF86AudioStop", "stop"),
    }
    if op not in mapa:
        return _err(f"Operacao de midia desconhecida: {op}. Use play_pause, proxima, anterior ou parar.")
    tecla, player_op = mapa[op]
    playerctl = qual("playerctl")
    if playerctl:
        rc, _, err = rodar([playerctl, player_op], timeout=5)
        if rc == 0:
            return _ok(f"Controle de midia enviado ao player: {op}.")
    xdotool = qual("xdotool")
    if not xdotool:
        return _err("Nem playerctl nem xdotool disponiveis para controlar midia.")
    rc, _, err = rodar([xdotool, "key", tecla], timeout=5)
    if rc != 0:
        return _err(f"Falha ao enviar tecla de midia: {err}")
    nomes = {"play_pause": "alternar play/pause", "tocar": "tocar", "play": "tocar", "pausar": "pausar", "pause": "pausar",
             "proxima": "proxima faixa", "pular": "proxima faixa", "anterior": "faixa anterior", "voltar": "faixa anterior",
             "parar": "parar reproducao", "stop": "parar reproducao"}
    return _ok(f"Comando de midia ({nomes.get(op, op)}) enviado no PC.")


def ac_bluetooth(p: dict) -> dict:
    op = str(p.get("operacao") or "status").lower().strip()
    bc = qual("bluetoothctl")
    rfkill = qual("rfkill")
    if op in ("ligar", "on"):
        if bc:
            rodar([bc, "power", "on"], timeout=6)
        if rfkill:
            rodar([rfkill, "unblock", "bluetooth"], timeout=6)
        return _ok("Comando para ligar o Bluetooth enviado.")
    if op in ("desligar", "off"):
        if bc:
            rodar([bc, "power", "off"], timeout=6)
        return _ok("Comando para desligar o Bluetooth enviado.")
    if not bc:
        return _err("bluetoothctl nao instalado neste computador.")
    rc, out, _ = rodar([bc, "show"], timeout=6)
    m = re.search(r"Powered:\s*(\w+)", out)
    powered = m.group(1) if m else "desconhecido"
    return _ok(f"Bluetooth esta {'ligado' if powered.lower() == 'yes' else powered}.", dados={"powered": powered})


def ac_energia(p: dict) -> dict:
    op = str(p.get("operacao") or "bloquear").lower().strip()
    if op in ("bloquear", "lock"):
        rc, _, err = rodar(["loginctl", "lock-session"], timeout=6)
        if rc != 0:
            # fallback comum X11
            lock = qual(["xfce4-screensaver-command", "xscreensaver-command", "i3lock", "slock"])
            if lock and "i3lock" in lock or (lock and "slock" in lock):
                subprocess.Popen([lock], start_new_session=True, env=ambiente_grafico())
                rc = 0
            elif lock and "screensaver" in lock:
                flag = "-l" if "xfce4" in lock else "-lock"
                rc, _, err = rodar([lock, flag], timeout=6)
        if rc != 0:
            return _err(f"Nao consegui bloquear a tela: {err}")
        return _ok("Tela do computador bloqueada.")
    # Acoes de energia que alteram ligacao da maquina: agendadas 3s depois para dar tempo de a MAX falar antes!
    mapa = {
        "suspender": (["systemctl", "suspend"], "O computador vai suspender em 3 segundos."),
        "hibernar": (["systemctl", "hibernate"], "O computador vai hibernar em 3 segundos."),
        "reiniciar": (["systemctl", "reboot"], "O computador vai reiniciar em 5 segundos."),
        "desligar": (["systemctl", "poweroff"], "O computador vai desligar em 5 segundos."),
    }
    if op not in mapa:
        return _err(f"Operacao de energia desconhecida: {op}. Use bloquear, suspender, reiniciar ou desligar.")
    cmd, aviso = mapa[op]
    espera = 5 if op in ("reiniciar", "desligar") else 3

    def _executar_depois():
        time.sleep(espera)
        log_local(f"Executando comando de energia agendado: {op}")
        subprocess.run(cmd, env=ambiente_grafico(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    threading.Thread(target=_executar_depois, daemon=True).start()
    log_local(f"Acao de energia agendada para daqui a {espera}s: {op}")
    return _ok(aviso)


ACOES_LOCAL = {
    "info_sistema": ac_info_sistema,
    "bateria": ac_bateria,
    "rede": ac_rede,
    "volume": ac_volume,
    "brilho": ac_brilho,
    "abrir_app": ac_abrir_app,
    "abrir_url": ac_abrir_url,
    "digitar_texto": ac_digitar_texto,
    "tecla": ac_tecla,
    "mouse": ac_mouse,
    "janelas": ac_janelas,
    "janela_acao": ac_janela_acao,
    "fechar_app": ac_fechar_app,
    "processos": ac_processos,
    "encerrar_processo": ac_encerrar_processo,
    "listar_diretorio": ac_listar_diretorio,
    "ler_arquivo": ac_ler_arquivo,
    "escrever_arquivo": ac_escrever_arquivo,
    "procurar_arquivo": ac_procurar_arquivo,
    "executar_comando": ac_executar_comando,
    "print_tela": ac_print_tela,
    "capturar_tela": ac_print_tela,
    "capturar_camera": ac_capturar_camera,
    "notificar": ac_notificar,
    "midia": ac_midia,
    "bluetooth": ac_bluetooth,
    "energia": ac_energia,
}


def executar_comando_local(cmd: dict) -> dict:
    cid = cmd.get("id")
    acao = str(cmd.get("acao") or "").strip()
    params = cmd.get("parametros") or {}
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    # Defesa local: nao executa comando cujo id de criacao ja esteja vencido ha muito tempo (campo enviado pelo backend)
    exp_ts = cmd.get("expira_em_ts")
    if exp_ts and time.time() > float(exp_ts) + 10:
        return {"comando_id": cid, "sucesso": False, "saida": "Comando expirado antes da execucao (descartado por seguranca).", "erro": "expirado"}
    fn = ACOES_LOCAL.get(acao)
    if not fn:
        return {"comando_id": cid, "sucesso": False, "saida": f"Acao '{acao}' nao reconhecida pelo agente local.", "erro": "acao_desconhecida"}
    log_local(f"Recebido #{cid} acao={acao} params={json.dumps(params, ensure_ascii=False)[:200]}")
    try:
        r = fn(params)
        ok = bool(r.get("sucesso"))
        log_local(f"Resultado #{cid} sucesso={ok} saida={str(r.get('saida', ''))[:180]!r}")
        out = {"comando_id": cid, "sucesso": ok, "saida": str(r.get("saida", ""))[:24000]}
        if r.get("erro"):
            out["erro"] = str(r["erro"])[:1000]
        if r.get("dados") is not None:
            try:
                out["dados_json"] = json.dumps(r["dados"], ensure_ascii=False)[:12000]
            except Exception:
                pass
        if r.get("anexo_base64"):
            out["anexo_base64"] = r["anexo_base64"]
            out["anexo_tipo"] = r.get("anexo_tipo", "image/jpeg")
        return out
    except Exception as e:
        log_local(f"Excecao em #{cid}: {e}")
        return {"comando_id": cid, "sucesso": False, "saida": f"Erro interno ao executar {acao}: {e}", "erro": str(e)[:500]}


# ============================================================================
# Pareamento, persistencia segura e loop de conexao com a MAX
# ============================================================================

def carregar_config() -> dict:
    try:
        if ARQUIVO_CONFIG.exists():
            return json.loads(ARQUIVO_CONFIG.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def salvar_config(cfg: dict) -> None:
    PASTA_CONFIG.mkdir(parents=True, exist_ok=True)
    tmp = ARQUIVO_CONFIG.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(ARQUIVO_CONFIG)
    os.chmod(ARQUIVO_CONFIG, 0o600)


def resolver_servidor(arg_servidor: str | None = None, cfg: dict | None = None) -> str:
    cfg = cfg or {}
    candidatos = [
        arg_servidor,
        os.environ.get("MAX_SERVIDOR"),
        cfg.get("servidor"),
    ]
    if SERVIDOR_PADRAO and not SERVIDOR_PADRAO.startswith("__"):
        candidatos.append(SERVIDOR_PADRAO)
    candidatos.append("https://max-assistente.onrender.com")
    for c in candidatos:
        if c and str(c).strip():
            return str(c).strip().rstrip("/")
    return "https://max-assistente.onrender.com"


def parear(servidor: str, codigo: str) -> dict:
    print(f"Conectando ao servidor MAX ({servidor}) para parear com codigo {codigo}...")
    print("(Na primeira vez o Render gratuito pode levar ate 60s acordando. Aguarde...)")
    resp = http_post(servidor, "/agente/pareamento/resgatar", {
        "codigo": codigo.strip(),
        "hostname": socket.gethostname(),
        "sistema": f"{platform.system()} {platform.release()}",
    }, timeout=90)
    token = resp.get("agent_token")
    if not token:
        raise RuntimeError(f"Resposta de pareamento invalida: {str(resp)[:200]}")
    cfg = {
        "servidor": servidor.rstrip("/"),
        "agent_token": token,
        "agente_id": resp.get("agente_id"),
        "nome": resp.get("nome") or socket.gethostname(),
        "pareado_em": agora_str(),
    }
    salvar_config(cfg)
    print(f"OK! Computador '{cfg['nome']}' pareado com sucesso (ID do agente: {cfg['agente_id']}).")
    print(f"Token exclusivo salvo em {ARQUIVO_CONFIG} (permissao 600).")
    return cfg


def instalar_servico_usuario() -> str:
    destino_dir = Path.home() / ".local" / "share" / "max"
    destino_dir.mkdir(parents=True, exist_ok=True)
    destino_script = destino_dir / "agente_max.py"
    origem = Path(__file__).resolve()
    if origem != destino_script:
        shutil.copyfile(origem, destino_script)
    os.chmod(destino_script, 0o755)

    unit_dir = Path.home() / ".config" / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    unit_file = unit_dir / "max-agente.service"
    unit_file.write_text(
        "[Unit]\n"
        "Description=MAX Agente Local (Ponte segura com a MAX na nuvem)\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        f"ExecStart={sys.executable} {destino_script}\n"
        f"WorkingDirectory={Path.home()}\n"
        "Restart=always\n"
        "RestartSec=5\n"
        f"Environment=DISPLAY={os.environ.get('DISPLAY') or ':0'}\n\n"
        "[Install]\n"
        "WantedBy=default.target\n",
        encoding="utf-8",
    )
    rodar(["systemctl", "--user", "daemon-reload"], timeout=10)
    rc, _, err = rodar(["systemctl", "--user", "enable", "--now", "max-agente.service"], timeout=15)
    if rc != 0:
        return f"Script instalado em {destino_script}, mas o systemd --user retornou: {err}. Rode manualmente: python3 {destino_script}"
    log_local(f"Servico systemd --user instalado e iniciado ({destino_script})")
    return (
        f"Servico 'max-agente.service' instalado e iniciado!\n"
        f"- Script: {destino_script}\n"
        f"- Inicia automaticamente quando voce entrar na sua sessao.\n"
        f"- Comandos uteis: systemctl --user status max-agente | systemctl --user restart max-agente | systemctl --user stop max-agente"
    )


PARAR = threading.Event()


def _tratar_sinal(signum, frame):
    PARAR.set()


def loop_principal(cfg: dict) -> None:
    servidor = cfg["servidor"].rstrip("/")
    token = cfg["agent_token"]
    pendentes: list[dict] = []
    backoff = 3
    print(f"[MAX Agente] Conectado como '{cfg.get('nome')}' -> {servidor}")
    print("[MAX Agente] Ponte ativa. Pressione Ctrl+C para parar (ou pare o servico systemd).")
    log_local(f"Iniciando loop principal para {servidor} (agente {cfg.get('agente_id')})")
    sinais = {signal.SIGINT, signal.SIGTERM}
    for s in sinais:
        try:
            signal.signal(s, _tratar_sinal)
        except Exception:
            pass

    while not PARAR.is_set():
        try:
            info = coletar_info(forcar=False)
            enviados_ids = [r["comando_id"] for r in pendentes]
            resp = http_post(
                servidor,
                "/agente/sincronizar",
                {"info": info, "resultados": pendentes, "espera_max": 10},
                token_agente=token,
                timeout=80,
            )
            pendentes = []
            backoff = 3  # sucesso zera backoff
            comandos = resp.get("comandos") or []
            if comandos:
                print(f"[MAX Agente] Executando {len(comandos)} comando(s) da MAX...")
            for cmd in comandos:
                if PARAR.is_set():
                    break
                res = executar_comando_local(cmd)
                pendentes.append(res)
            # Se nao executou nada, o proximo loop ja abre long-poll de 10s (que atualiza heartbeat automaticamente)
            if pendentes:
                # envia resultados imediatamente em vez de esperar o proximo ciclo
                continue
            # Pequena pausa curta antes de reabrir long-poll (evita ciclo apertado se o servidor nao segurar a conexao)
            PARAR.wait(float(resp.get("pausa_apos_ms", 200)) / 1000.0)
        except urllib.error.HTTPError as e:
            corpo = ""
            try:
                corpo = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if e.code in (401, 403):
                msg = f"Token do agente recusado ({e.code}) — possivel revogacao pelo painel. Re-pareie com --parear CODIGO."
                print("[MAX Agente]", msg)
                log_local(msg + " " + corpo)
                PARAR.wait(60)
                continue
            espera = min(30, backoff)
            print(f"[MAX Agente] Servidor respondeu HTTP {e.code}. Nova tentativa em {espera}s...")
            log_local(f"HTTP {e.code} em /agente/sincronizar: {corpo[:150]}")
            PARAR.wait(espera)
            backoff = min(30, backoff * 2)
        except Exception as e:
            espera = min(30, backoff)
            print(f"[MAX Agente] Sem conexao com a nuvem ({str(e)[:120]}). Nova tentativa em {espera}s...")
            log_local(f"Erro de conexao em /agente/sincronizar: {e}")
            PARAR.wait(espera)
            backoff = min(30, backoff * 2)

    log_local("Agente encerrado pelo usuario/sistema.")
    print("[MAX Agente] Encerrado com seguranca.")


def main() -> None:
    parser = argparse.ArgumentParser(description="MAX Agente Local — da acesso real e seguro da MAX ao seu computador.")
    parser.add_argument("--servidor", help="URL do backend MAX (ex.: https://max-assistente.onrender.com)")
    parser.add_argument("--parear", metavar="CODIGO", help="Codigo de pareamento de 6 digitos gerado no painel MAX (botao Meu PC)")
    parser.add_argument("--instalar", action="store_true", help="Instala script e servico systemd --user para iniciar automaticamente")
    parser.add_argument("--status", action="store_true", help="Mostra status local do pareamento e capacidades")
    args = parser.parse_args()

    cfg = carregar_config()
    servidor = resolver_servidor(args.servidor, cfg)
    if args.parear:
        cfg = parear(servidor, args.parear)
    else:
        if args.servidor:
            cfg["servidor"] = servidor
            salvar_config(cfg) if cfg.get("agent_token") else None

    if args.status:
        if not cfg.get("agent_token"):
            print("Ainda nao pareado. Gere um codigo no painel da MAX e rode: python3 agente_max.py --parear CODIGO")
            return
        print(f"Pareado como '{cfg.get('nome')}' no servidor {cfg.get('servidor')}")
        print(f"Config: {ARQUIVO_CONFIG}")
        info = coletar_info(forcar=True)
        print("Hardware/Sistema detectado agora:")
        print(json.dumps({k: v for k, v in info.items() if k != "capacidades"}, ensure_ascii=False, indent=2))
        print("Capacidades disponiveis:", ", ".join(info.get("capacidades", [])))
        return

    if args.instalar:
        if not carregar_config().get("agent_token"):
            print("ERRO: Pareie antes de instalar o servico (--parear CODIGO --instalar). Nada foi instalado sem token.")
            sys.exit(2)
        msg = instalar_servico_usuario()
        print(msg)
        # Se ja existe processo deste loop rodando manualmente, nao duplicamos loop aqui
        return

    if not cfg.get("agent_token"):
        print("=" * 68)
        print("MAX Agente Local ainda NAO esta pareado com sua conta MAX.")
        print("Passo a passo (30 segundos):")
        print("1. Abra a MAX no navegador e entre na sua conta MASTER.")
        print("2. Clique no botao 'Meu PC' (icone 🖥) -> 'Gerar codigo de pareamento'.")
        print("3. Rode neste terminal:")
        print(f"   python3 {Path(__file__).name} --servidor {servidor} --parear SEU_CODIGO --instalar")
        print("=" * 68)
        sys.exit(1)

    # Garante DISPLAY e ambiente corretos ao rodar de terminal/servico
    os.environ.update({k: v for k, v in ambiente_grafico().items() if k in ("DISPLAY", "XAUTHORITY")})
    loop_principal(cfg)


if __name__ == "__main__":
    main()
