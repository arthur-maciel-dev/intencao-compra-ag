// Monta o .docx no formato SBC a partir de artigo.json (gerado por tex2json.py).
// Regras do template SBC: A4; margens 3,5 (sup.), 2,5 (inf.), 3,0 (laterais) cm;
// Times 12 pt, 6 pt antes de cada parágrafo, recuo de 1,27 cm (exceto o 1.º da seção);
// título 16 pt negrito; seções 13 pt e subseções 12 pt em negrito, 12 pt antes;
// abstract/resumo com recuo de 0,8 cm dos dois lados; legendas Helvetica 10 pt negrito;
// referências 12 pt, 6 pt antes, recuo deslocado de 0,5 cm.
// Uso: node build_docx.js artigo.json saida.docx
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, BorderStyle, TabStopType, VerticalAlign,
} = require("docx");

const [, , ENTRADA, SAIDA] = process.argv;
const d = JSON.parse(fs.readFileSync(ENTRADA, "utf8"));

const CM = 567;                       // twips por cm
const LARG = 11906 - 2 * 3 * CM;      // largura útil (A4 - margens laterais)
const TIMES = "Times New Roman";

function runs(lista, base = {}) {
  return lista.map((r) => r.br ? new TextRun({ break: 1 }) : new TextRun({
    text: r.t,
    bold: r.bold || base.bold,
    italics: r.it || base.italics,
    superScript: r.sup,
    subScript: r.sub,
    font: r.mono ? "Courier New" : (base.font || TIMES),
    size: base.size || 24,
    highlight: r.hl ? "yellow" : undefined,
  }));
}

function legenda(prefixo, num, lista) {
  const texto = lista.map((r) => r.t).join("");
  const curta = (prefixo.length + texto.length) < 95;
  return new Paragraph({
    alignment: curta ? AlignmentType.CENTER : AlignmentType.JUSTIFIED,
    indent: curta ? undefined : { left: Math.round(0.8 * CM), right: Math.round(0.8 * CM) },
    spacing: { before: 120, after: 120 },
    keepNext: prefixo === "Tabela",
    children: [new TextRun({ text: `${prefixo} ${num}. `, bold: true, font: "Arial", size: 20 }),
      ...runs(lista, { bold: true, font: "Arial", size: 20 })],
  });
}

const SEM = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const regra = (tam) => ({ style: BorderStyle.SINGLE, size: tam, color: "000000" });

function tabela(b) {
  // larguras proporcionais ao maior texto de cada coluna
  const maior = Array(b.ncol).fill(6);
  b.linhas.forEach((l) => l.cel.forEach((c, j) => {
    maior[j] = Math.max(maior[j], c.runs.map((r) => r.t).join("").length);
  }));
  const total = Math.min(LARG, maior.reduce((a, x) => a + x, 0) * 125);
  const larg = maior.map((m) => Math.floor(total * m / maior.reduce((a, x) => a + x, 0)));
  larg[larg.length - 1] += total - larg.reduce((a, x) => a + x, 0);

  const cobre = Array(b.ncol).fill(0);           // linhas ainda cobertas por \multirow
  const linhas = b.linhas.map((l, i) => {
    const topo = l.regra === "toprule" || i === 0 ? regra(12) : l.regra === "midrule" ? regra(4) : SEM;
    const celulas = [];
    l.cel.forEach((c, j) => {
      if (cobre[j] > 0) { cobre[j]--; return; }
      const span = c.rowspan || 1;
      if (span > 1) cobre[j] = span - 1;
      const ultima = b.linhas[i + span - 1];
      celulas.push(new TableCell({
        width: { size: larg[j], type: WidthType.DXA },
        rowSpan: span > 1 ? span : undefined,
        verticalAlign: VerticalAlign.CENTER,
        margins: { top: 30, bottom: 30, left: 80, right: 80 },
        borders: { top: topo, bottom: ultima.fim ? regra(12) : SEM, left: SEM, right: SEM },
        children: [new Paragraph({
          alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          spacing: { before: 0, after: 0 },
          children: runs(c.runs, { size: 21 }),
        })],
      }));
    });
    return new TableRow({ children: celulas, cantSplit: true });
  });
  return new Table({
    alignment: AlignmentType.CENTER,
    width: { size: total, type: WidthType.DXA },
    columnWidths: larg,
    borders: { top: SEM, bottom: SEM, left: SEM, right: SEM, insideHorizontal: SEM, insideVertical: SEM },
    rows: linhas,
  });
}

const filhos = [];

// ---------------------------------------------------------------- cabeçalho
filhos.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 },
  children: d.titulo.flatMap((t, i) => [
    ...(i ? [new TextRun({ break: 1 })] : []),
    new TextRun({ text: t, bold: true, size: 32, font: TIMES })]),
}));
filhos.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 },
  children: d.autores.flatMap((a, i) => [
    new TextRun({ text: (i ? ", " : "") + a.nome, bold: true, size: 24, font: TIMES,
      highlight: a.nome.startsWith("[") ? "yellow" : undefined }),
    new TextRun({ text: a.inst, superScript: true, bold: true, size: 24, font: TIMES })]),
}));
filhos.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 },
  children: [new TextRun({ text: "1", superScript: true, size: 24, font: TIMES }),
    ...d.endereco.flatMap((t, i) => [...(i ? [new TextRun({ break: 1 })] : []),
      new TextRun({ text: t, size: 24, font: TIMES })])],
}));
if (d.email) filhos.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 120 },
  children: [new TextRun({ text: d.email, font: "Courier New", size: 20,
    highlight: d.email.includes("TODO") ? "yellow" : undefined })],
}));

for (const [bloco, primeiro] of [[d.abstract, true], [d.resumo, false]]) {
  bloco.pars.forEach((p, i) => filhos.push(new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    indent: { left: Math.round(0.8 * CM), right: Math.round(0.8 * CM) },
    spacing: { before: i === 0 ? (primeiro ? 360 : 240) : 120 },
    children: [
      ...(i === 0 ? [new TextRun({ text: bloco.rotulo + " ", bold: true, italics: true, size: 24, font: TIMES })] : []),
      ...runs(p, { italics: true })],
  })));
}

// ---------------------------------------------------------------- corpo
for (const b of d.blocos) {
  if (b.tipo === "h1" || b.tipo === "h2") {
    filhos.push(new Paragraph({
      spacing: { before: 240, after: 0 }, keepNext: true,
      children: [new TextRun({ text: b.texto, bold: true, size: b.tipo === "h1" ? 26 : 24, font: TIMES })],
    }));
  } else if (b.tipo === "p") {
    filhos.push(new Paragraph({
      alignment: AlignmentType.JUSTIFIED,
      spacing: { before: 120 },
      indent: b.recuo ? { firstLine: Math.round(1.27 * CM) } : undefined,
      children: runs(b.runs),
    }));
  } else if (b.tipo === "eq") {
    filhos.push(new Paragraph({
      spacing: { before: 120, after: 0 },
      tabStops: [{ type: TabStopType.CENTER, position: Math.round(LARG / 2) },
        { type: TabStopType.RIGHT, position: LARG }],
      children: [new TextRun({ text: "\t" }),
        // PNG a 300 dpi inserido no tamanho natural (96 px por polegada)
        new ImageRun({ type: "png", data: fs.readFileSync(b.img),
          transformation: { width: Math.round(b.w * 96 / 300), height: Math.round(b.h * 96 / 300) } }),
        new TextRun({ text: b.pont + "\t(" + b.num + ")", font: TIMES, size: 24 })],
    }));
  } else if (b.tipo === "fig") {
    const w = Math.round(b.frac * LARG / 15);       // px (96 dpi): 1 px = 15 twips
    filhos.push(new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 240, after: 0 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(b.arq),
        transformation: { width: w, height: Math.round(w * b.h / b.w) } })],
    }));
    filhos.push(legenda("Figura", b.num, b.cap));
  } else if (b.tipo === "tab") {
    filhos.push(legenda("Tabela", b.num, b.cap));
    filhos.push(tabela(b));
  } else if (b.tipo === "code") {
    b.linhas.forEach((l, i) => filhos.push(new Paragraph({
      spacing: { before: i === 0 ? 120 : 0, after: 0, line: 220 },
      children: [new TextRun({ text: l.length ? l : " ", font: "Courier New", size: 16 })],
    })));
  } else if (b.tipo === "ref") {
    filhos.push(new Paragraph({
      spacing: { before: 120 },
      indent: { left: Math.round(0.5 * CM), hanging: Math.round(0.5 * CM) },
      children: runs(b.runs),
    }));
  }
}

const doc = new Document({
  creator: d.autores.map((a) => a.nome).join(", "),
  title: d.titulo.join(" "),
  styles: { default: { document: { run: { font: TIMES, size: 24 }, paragraph: { spacing: { line: 240 } } } } },
  sections: [{
    properties: {
      page: {
        size: { width: 11906, height: 16838 },
        margin: { top: Math.round(3.5 * CM), bottom: Math.round(2.5 * CM), left: 3 * CM, right: 3 * CM,
          header: 0, footer: 0 },
      },
    },
    children: filhos,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(SAIDA, buf);
  console.log(`gerado: ${SAIDA}`);
});
