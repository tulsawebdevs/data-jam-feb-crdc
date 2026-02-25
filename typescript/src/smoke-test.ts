import { readFileSync, readdirSync } from "node:fs";
import path from "node:path";

function main(): void {
  const repoRoot = path.resolve(__dirname, "..", "..");
  const base = path.join(repoRoot, "data", "raw");
  const schDir = path.join(base, "SCH");
  const leaDir = path.join(base, "LEA");

  const schFiles = readdirSync(schDir).filter((f) =>
    f.toLowerCase().endsWith(".csv"),
  );
  const leaFiles = readdirSync(leaDir).filter((f) =>
    f.toLowerCase().endsWith(".csv"),
  );

  if (schFiles.length === 0 && leaFiles.length === 0) {
    throw new Error("No CSV datasets found under SCH/ or LEA/.");
  }

  const sampleRelPath =
    schFiles.length > 0
      ? path.join("SCH", schFiles[0])
      : path.join("LEA", leaFiles[0]);
  const sampleAbsPath = path.join(base, sampleRelPath);

  const lines = readFileSync(sampleAbsPath, "utf8")
    .split(/\r?\n/)
    .filter(Boolean);
  const preview = lines.slice(0, 5);

  console.log("TypeScript smoke test: OK");
  console.log(`Repository root: ${base}`);
  console.log(`SCH files: ${schFiles.length}`);
  console.log(`LEA files: ${leaFiles.length}`);
  console.log(`Sample file: ${sampleRelPath}`);
  console.log(`Total non-empty lines: ${lines.length}`);
  console.log("Preview (first up to 5 lines):");
  preview.forEach((line) => console.log(`  ${line}`));
}

main();
