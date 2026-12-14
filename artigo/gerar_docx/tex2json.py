"""
Converte artigo.tex (+ referencias.bib) numa estrutura JSON que build_docx.js
transforma num .docx no formato SBC. Cobre só os comandos usados no artigo.

Uso:  python tex2json.py ../artigo.tex ../referencias.bib saida.json
"""
import json
import re
import struct
import sys
from pathlib import Path

TEX, BIB, SAIDA = map(Path, sys.argv[1:4])
DIR = TEX.parent
src = TEX.read_text(encoding="utf-8")
src = re.sub(r"(?<!\\)%.*", "", src)                      # remove comentários

# ------------------------------------------------------------------ texto
SIMPLES = {r"\textordmasculine": "º", r"\textordfeminine": "ª", r"\ldots": "…",
           r"\%": "%", r"\$": "$", r"\&": "&", r"\_": "_", "---": "—", "--": "–",
           "``": "“", "''": "”", "~": "\u00a0", r"\ ": " ", r"\,": "\u2009"}
ACENTOS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", "~": "\u0303", '"': "\u0308", "c": "\u0327"}


def acentos(s):
    s = re.sub(r"\{\\([`'^~\"])\{?\\?([a-zA-Z])\}?\}", lambda m: m.group(2) + ACENTOS[m.group(1)], s)
    s = re.sub(r"\\([`'^~\"])\{?\\?([a-zA-Z])\}?", lambda m: m.group(2) + ACENTOS[m.group(1)], s)
    s = re.sub(r"\{\\c\s*\{?([a-zA-Z])\}?\}|\\c\s*\{?([a-zA-Z])\}?",
               lambda m: (m.group(1) or m.group(2)) + ACENTOS["c"], s)
    import unicodedata
    return unicodedata.normalize("NFC", s)


MATH = {r"\alpha": "α", r"\beta": "β", r"\sigma": "σ", r"\varphi": "φ", r"\in": "∈",
        r"\approx": "≈", r"\times": "×", r"\pm": "±", r"\leq": "≤", r"\geq": "≥",
        r"\min": "min", r"\max": "max", r"\arg": "arg ", r"\sum": "Σ", r"\lVert": "‖",
        r"\rVert": "‖", r"\left": "", r"\right": "", r"\quad": "\u2003", r"\qquad": "\u2003\u2003",
        r"\textstyle": "", r"\,": "\u2009", r"\ ": " ", r"\%": "%", r"\mathcal": ""}


def grupo(s, i):
    """Devolve (conteúdo do grupo {...} ou 1 token que começa em i, próximo índice)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i < len(s) and s[i] == "{":
        nivel, j = 0, i
        while True:
            if s[j] == "{":
                nivel += 1
            elif s[j] == "}":
                nivel -= 1
                if nivel == 0:
                    return s[i + 1:j], j + 1
            j += 1
    if s[i] == "\\":
        m = re.match(r"\\[a-zA-Z]+|\\.", s[i:])
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def math_runs(s, fmt=None):
    """Matemática simples -> runs (itálico para letras, sobrescrito/subscrito)."""
    fmt = fmt or {}
    runs, i = [], 0
    s = s.replace("{,}", ",")
    while i < len(s):
        c = s[i]
        if c in "^_":
            g, i = grupo(s, i + 1)
            sub = math_runs("T" if g == r"\top" else g, fmt)
            for r in sub:
                r["sup" if c == "^" else "sub"] = True
            runs += sub
        elif c == "\\":
            m = re.match(r"\\[a-zA-Z]+|\\.", s[i:])
            cmd = m.group(0)
            i += len(cmd)
            if cmd in (r"\mathbf", r"\boldsymbol"):
                g, i = grupo(s, i)
                runs += math_runs(g, {**fmt, "bold": True})
            elif cmd in (r"\mathrm", r"\text"):
                g, i = grupo(s, i)
                runs.append({"t": g, **fmt})
            elif cmd == r"\hat":
                g, i = grupo(s, i)
                sub = math_runs(g, fmt)
                sub[-1]["t"] += "\u0302"
                runs += sub
            elif cmd in (r"\frac", r"\tfrac"):
                a, i = grupo(s, i)
                b, i = grupo(s, i)
                runs += math_runs(a, fmt) + [{"t": "/", **fmt}] + math_runs(b, fmt)
            else:
                runs.append({"t": MATH.get(cmd, cmd.lstrip("\\")), **fmt})
        elif c in "{}":
            i += 1
        elif c.isalpha():
            runs.append({"t": c, "it": True, **fmt})
            i += 1
        else:
            runs.append({"t": {"-": "−", " ": ""}.get(c, c), **fmt})
            i += 1
    return [r for r in runs if r["t"]]


LABELS, CITES = {}, {}


def inline(s, fmt=None):
    """Texto LaTeX em linha -> lista de runs {t, bold, it, sup, sub, mono, hl}."""
    fmt = fmt or {}
    runs, buf, i = [], "", 0

    def solta():
        nonlocal buf
        if buf:
            t = buf
            for k, v in SIMPLES.items():
                t = t.replace(k, v)
            t = re.sub(r"\s+", " ", acentos(t)).replace("{", "").replace("}", "")
            runs.append({"t": t, **fmt})
            buf = ""

    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s) and s[i + 1] in "$%&_ ,":   # \$ \% \& \_ "\ " \,
            buf += s[i:i + 2]
            i += 2
        elif c == "$":
            solta()
            j = s.index("$", i + 1)
            runs += math_runs(s[i + 1:j], fmt)
            i = j + 1
        elif c == "\\" and re.match(r"\\[a-zA-Z]+", s[i:]):
            cmd = re.match(r"\\[a-zA-Z]+", s[i:]).group(0)
            if cmd in (r"\textbf", r"\emph", r"\textit", r"\texttt", r"\url", r"\cite", r"\ref", r"\label"):
                solta()
                g, i = grupo(s, i + len(cmd))
                if cmd == r"\textbf":
                    runs += inline(g, {**fmt, "bold": True})
                elif cmd in (r"\emph", r"\textit"):
                    runs += inline(g, {**fmt, "it": True})
                elif cmd in (r"\texttt", r"\url"):
                    runs.append({"t": g, **fmt, "mono": cmd == r"\texttt", "hl": "TODO" in g})
                elif cmd == r"\cite":
                    rot = ", ".join(CITES[k.strip()]["rotulo"] for k in g.split(","))
                    runs.append({"t": f"[{rot}]", **fmt})
                elif cmd == r"\ref":
                    runs.append({"t": LABELS.get(g, "??"), **fmt})
            elif cmd in SIMPLES:
                buf += s[i:i + len(cmd)]
                i += len(cmd)
            elif cmd in (r"\textordmasculine", r"\textordfeminine", r"\ldots"):
                buf += cmd
                i += len(cmd)
            else:                                    # \small, \centering etc.: ignora
                i += len(cmd)
        elif c == "\\" and i + 1 < len(s) and s[i + 1] == "\\":
            solta()
            runs.append({"t": "", "br": True})
            i += 2
        else:
            buf += c
            i += 1
    solta()
    for r in runs:                                   # marca o que o grupo ainda precisa preencher
        if re.search(r"TODO|\[Integrante|\[link", r["t"]):
            r["hl"] = True
    return runs


# ------------------------------------------------------------ bibliografia
def ler_bib(texto):
    ents = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", texto, re.S):
        tipo, chave, corpo = m.group(1).lower(), m.group(2).strip(), m.group(3)
        campos = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", corpo):
            campos[f.group(1).lower()] = f.group(2).strip()
        ents[chave] = {"tipo": tipo, **campos}
    return ents


def limpa(s):
    s = s.replace(r"\{", "\x00").replace(r"\}", "\x01")      # chaves literais
    s = acentos(s)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    for k, v in SIMPLES.items():
        s = s.replace(k, v)
    s = s.replace(r"\textordmasculine", "º").replace(r"\ ", " ")
    s = re.sub(r"\s+", " ", s.replace("{", "").replace("}", "")).strip()
    return s.replace("\x00", "{").replace("\x01", "}").replace("\\@", "@")


def sentenca(titulo):
    """change.case$ "t": minúsculas, exceto 1.ª letra e o que está entre chaves."""
    out, nivel = "", 0
    for k, c in enumerate(titulo):
        if c == "{":
            nivel += 1
        elif c == "}":
            nivel -= 1
        out += c if (nivel > 0 or k == 0) else c.lower()
    return limpa(out)


def nomes(campo):
    lista = []
    for a in re.split(r"\s+and\s+", campo):
        a = a.strip()
        if a == "others":
            lista.append(("others", ""))
        elif a.startswith("{"):
            lista.append((limpa(a), ""))              # nome institucional
        elif "," in a:
            ult, prim = [p.strip() for p in a.split(",", 1)]
            ini = " ".join(p[0] + "." for p in limpa(prim).replace(".", " ").split())
            lista.append((limpa(ult), ini))
        else:
            lista.append((limpa(a), ""))
    return lista


def autores_ref(lista):
    fmt = [("et al." if u == "others" else (f"{u}, {i}" if i else u)) for u, i in lista]
    if lista and lista[-1][0] == "others":
        return ", ".join(fmt[:-1]) + " et al."
    if len(fmt) == 1:
        return fmt[0]
    if len(fmt) == 2:
        return f"{fmt[0]} and {fmt[1]}"
    return ", ".join(fmt[:-1]) + ", and " + fmt[-1]


def rotulo(lista, ano):
    ult = [u for u, _ in lista]
    if len(ult) == 1:
        nome = ult[0]
    elif len(ult) == 2 and ult[1] != "others":
        nome = f"{ult[0]} and {ult[1]}"
    else:
        nome = f"{ult[0]} et al."
    return f"{nome} {ano}"


def referencia(e):
    """Runs de uma referência no estilo sbc.bst (derivado do apalike)."""
    lista = nomes(e["author"])
    r = [{"t": f"{autores_ref(lista)} ({e['year']}). "}]
    pag = limpa(e.get("pages", "")).replace("-", "–").replace("––", "–")
    if e["tipo"] == "book":
        r += [{"t": limpa(e["title"]), "it": True}, {"t": ". "}]
        cauda = ", ".join(x for x in [limpa(e.get("publisher", "")), limpa(e.get("address", ""))] if x)
        if e.get("edition"):
            cauda += f", {limpa(e['edition']).lower()} edition"
        r.append({"t": cauda + "."})
    else:
        r.append({"t": sentenca(e["title"]) + ". "})
        if e["tipo"] == "article":
            vol = limpa(e.get("volume", "")) + (f"({limpa(e['number'])})" if e.get("number") else "")
            r += [{"t": limpa(e["journal"]), "it": True}, {"t": f", {vol}:{pag}."}]
        elif e["tipo"] in ("inproceedings", "incollection"):
            r.append({"t": "In "})
            if e.get("editor"):
                ed = nomes(e["editor"])
                r.append({"t": autores_ref(ed) + (", editors, " if len(ed) > 1 else ", editor, ")})
            r.append({"t": limpa(e["booktitle"]), "it": True})
            if e["tipo"] == "inproceedings":
                r.append({"t": (f", pages {pag}" if pag else "") +
                          (f", {limpa(e['address'])}" if e.get("address") else "") + ". " +
                          (limpa(e["publisher"]) + "." if e.get("publisher") else "")})
            else:
                r.append({"t": (f", pages {pag}" if pag else "") + ". " +
                          ", ".join(limpa(e[k]) for k in ("publisher", "address") if e.get(k)) + "."})
        elif e["tipo"] == "techreport":
            r.append({"t": f"Technical report, {limpa(e['institution'])}, {limpa(e.get('address', ''))}."})
        elif e["tipo"] == "misc":
            if e.get("howpublished"):
                r.append({"t": limpa(e["howpublished"]) + "."})
    if e.get("note"):
        r[-1]["t"] = r[-1]["t"].rstrip() + " "
        r.append({"t": limpa(e["note"]) + "."})
    r[-1]["t"] = r[-1]["t"].replace("..", ".").rstrip()
    return r


bib = ler_bib(BIB.read_text(encoding="utf-8"))
citadas = []
for g in re.findall(r"\\cite\{([^}]*)\}", src):
    for k in g.split(","):
        k = k.strip()
        if k not in citadas:
            citadas.append(k)
for k in citadas:
    e = bib[k]
    CITES[k] = {"rotulo": rotulo(nomes(e["author"]), e["year"]),
                "ordem": (limpa(e["author"]).lower(), e["year"]), "runs": referencia(e)}

# ------------------------------------------------------- 1.ª passagem: rótulos
corpo_ini = src.index(r"\maketitle") + len(r"\maketitle")
corpo = src[corpo_ini:]
corpo = re.sub(r"\\begin\{(abstract|resumo)\}.*?\\end\{\1\}", "", corpo, flags=re.S)  # já vão no cabeçalho
sec = sub = fig = tab = eq = 0
apendice = False
for m in re.finditer(r"\\(section|subsection|appendix|caption|begin\{equation\}|label)\b(\{([^}]*)\})?", corpo):
    k, arg = m.group(1), m.group(3)
    if k == "appendix":
        apendice, sec = True, 0
    elif k == "section":
        sec, sub = sec + 1, 0
        atual = (chr(64 + sec) if apendice else str(sec))
    elif k == "subsection":
        sub += 1
        atual = f"{chr(64 + sec) if apendice else sec}.{sub}"
    elif k == "caption":
        pass
    elif k == "begin{equation}":
        eq += 1
        atual = f"{eq}"
    elif k == "label":
        if arg.startswith("fig:"):
            fig += 1
            LABELS[arg] = str(fig)
        elif arg.startswith("tab:"):
            tab += 1
            LABELS[arg] = str(tab)
        else:
            LABELS[arg] = atual


# ------------------------------------------------------- 2.ª passagem: blocos
def png_tamanho(p):
    with open(p, "rb") as f:
        f.read(16)
        return struct.unpack(">II", f.read(8))


def tabela(bloco):
    tab_src = re.search(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", bloco, re.S)
    ncol = len(re.findall(r"[lcr]|p\{", tab_src.group(1)))
    linhas, regra = [], "top"
    for parte in re.split(r"(\\toprule|\\midrule|\\bottomrule|\\\\)", tab_src.group(2)):
        parte = parte.strip()
        if parte in (r"\toprule", r"\midrule"):
            regra = parte[1:]
        elif parte == r"\bottomrule":
            linhas[-1]["fim"] = True
        elif parte and parte != r"\\":
            celulas = [c.strip() for c in re.split(r"(?<!\\)&", parte)]
            cel = []
            for c in celulas:
                mr = re.match(r"\\multirow\{(\d+)\}\{\*\}\{(.*)\}$", c, re.S)
                cel.append({"runs": inline(mr.group(2)), "rowspan": int(mr.group(1))} if mr
                           else {"runs": inline(c)})
            linhas.append({"cel": cel, "regra": regra})
            regra = None
    return {"ncol": ncol, "linhas": linhas}


def caption(bloco):
    c, _ = grupo(bloco, bloco.index(r"\caption") + len(r"\caption"))
    return inline(c)


blocos = []
pos = 0
apendice = False
sec = sub = 0
primeiro = True
padrao = re.compile(r"\\(section|subsection)\{([^}]*)\}(\\label\{[^}]*\})?|\\appendix|"
                    r"\\begin\{(figure|table)\}.*?\\end\{\4\}|\\lstinputlisting(\[[^\]]*\])?\{([^}]*)\}|"
                    r"\\bibliographystyle\{[^}]*\}|\\bibliography\{[^}]*\}|\\end\{document\}", re.S)


def equacao_png(tex, n):
    """Desenha a equação (mathtext, fonte STIX, parecida com Times) e devolve o caminho."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "stix"
    m = re.sub(r"\s+", " ", tex.strip()).rstrip(" .,")
    m = re.sub(r"\\boldsymbol\{([^}]*)\}", r"\1", m)
    m = m.replace(r"\lVert", r"\|").replace(r"\rVert", r"\|").replace(r"\top", "T")
    m = m.replace(r"\frac", r"\dfrac")                          # fração em tamanho de equação
    arq = SAIDA.parent / f"eq_{n}.png"
    fig = plt.figure()
    fig.text(0, 0, f"${m}$", fontsize=12)
    fig.savefig(arq, dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    return str(arq)


def paragrafos(texto):
    global primeiro
    for par in re.split(r"\n\s*\n", texto):
        par = par.strip()
        if not par:
            continue
        partes = re.split(r"\\begin\{equation\}(.*?)\\end\{equation\}", par, flags=re.S)
        for k, p in enumerate(partes):
            if k % 2 == 1:
                n = len([b for b in blocos if b["tipo"] == "eq"]) + 1
                img = equacao_png(p, n)
                w, h = png_tamanho(img)
                blocos.append({"tipo": "eq", "img": img, "w": w, "h": h,
                               "pont": p.strip()[-1] if p.strip()[-1] in ".," else "", "num": n})
            elif p.strip():
                cont = k > 0                                  # continuação após equação: sem recuo
                blocos.append({"tipo": "p", "runs": inline(p.strip()), "recuo": not (primeiro or cont)})
                primeiro = False


for m in padrao.finditer(corpo):
    paragrafos(corpo[pos:m.start()])
    pos = m.end()
    t = m.group(0)
    if m.group(1) == "section":
        sec, sub = sec + 1, 0
        num = chr(64 + sec) if apendice else str(sec)
        blocos.append({"tipo": "h1", "texto": f"{num}. {limpa(m.group(2))}"})
        primeiro = True
    elif m.group(1) == "subsection":
        sub += 1
        num = f"{chr(64 + sec) if apendice else sec}.{sub}"
        blocos.append({"tipo": "h2", "texto": f"{num}. {limpa(m.group(2))}"})
        primeiro = True
    elif t == r"\appendix":
        apendice, sec = True, 0
    elif t.startswith(r"\begin{figure}"):
        img = re.search(r"\\includegraphics\[width=([\d.]*)\\textwidth\]\{([^}]*)\}", t)
        arq = DIR / "figuras" / img.group(2)
        w, h = png_tamanho(arq)
        lab = re.search(r"\\label\{([^}]*)\}", t).group(1)
        blocos.append({"tipo": "fig", "arq": str(arq), "frac": float(img.group(1) or 1), "w": w, "h": h,
                       "num": LABELS[lab], "cap": caption(t)})
    elif t.startswith(r"\begin{table}"):
        lab = re.search(r"\\label\{([^}]*)\}", t).group(1)
        blocos.append({"tipo": "tab", "num": LABELS[lab], "cap": caption(t), **tabela(t)})
    elif t.startswith(r"\lstinputlisting"):
        op = m.group(5) or ""
        linhas = (DIR / m.group(6)).read_text(encoding="utf-8").splitlines()
        a = int(re.search(r"firstline=(\d+)", op).group(1)) if "firstline" in op else 1
        b = int(re.search(r"lastline=(\d+)", op).group(1)) if "lastline" in op else len(linhas)
        blocos.append({"tipo": "code", "linhas": linhas[a - 1:b]})
    elif t.startswith(r"\bibliography{"):
        blocos.append({"tipo": "h1", "texto": "Referências", "sem_num": True})
        for k in sorted(citadas, key=lambda k: CITES[k]["ordem"]):
            blocos.append({"tipo": "ref", "runs": CITES[k]["runs"]})
paragrafos(corpo[pos:pos])

# ------------------------------------------------------------ cabeçalho
def ambiente(nome):
    return re.search(r"\\begin\{%s\}(.*?)\\end\{%s\}" % (nome, nome), src, re.S).group(1)


def resumo(nome, rotulo_txt):
    pars = [p.strip() for p in re.split(r"\n\s*\n", ambiente(nome)) if p.strip()]
    return {"rotulo": rotulo_txt, "pars": [inline(p) for p in pars]}


titulo, _ = grupo(src, src.index(r"\title") + len(r"\title"))
autor, _ = grupo(src, src.index(r"\author") + len(r"\author"))
endereco, _ = grupo(src, src.index(r"\address") + len(r"\address"))
m_email = re.search(r"\\email\{(.*)\}", endereco)
email = m_email.group(1) if m_email else ""
if m_email:
    endereco = endereco[:endereco.index(r"\email")]
autores = []
for a in autor.split(","):
    nome, inst = re.match(r"\s*(.*?)\\inst\{(\d+)\}", a, re.S).groups()
    autores.append({"nome": limpa(nome), "inst": inst})

doc = {
    "titulo": [limpa(l) for l in titulo.split(r"\\")],
    "autores": autores,
    "endereco": [limpa(l) for l in endereco.split(r"\\") if limpa(l)],
    "email": limpa(email),
    "abstract": resumo("abstract", "Abstract."),
    "resumo": resumo("resumo", "Resumo."),
    "blocos": blocos,
}
SAIDA.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(blocos)} blocos | {sum(b['tipo']=='fig' for b in blocos)} figuras | "
      f"{sum(b['tipo']=='tab' for b in blocos)} tabelas | {len(citadas)} referências")
print("rótulos:", {k: v for k, v in LABELS.items()})
