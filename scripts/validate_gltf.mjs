// Validate GLB files with the official Khronos glTF Validator. Needs: npm install gltf-validator@2.0.0-dev.3.10
// Usage: node scripts/validate_gltf.mjs FILE.glb...   Exits 1 if any file has errors.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, join } from "node:path";

const validator = createRequire(join(process.cwd(), "package.json"))("gltf-validator");
let failed = false;
for (const file of process.argv.slice(2)) {
  const report = await validator.validateBytes(new Uint8Array(readFileSync(file)));
  const { numErrors, numWarnings, numInfos, messages } = report.issues;
  console.log(`${basename(file)}: ${numErrors} errors, ${numWarnings} warnings, ${numInfos} infos`);
  const seen = new Map();
  for (const m of messages) seen.set(`${m.severity} ${m.code}`, (seen.get(`${m.severity} ${m.code}`) ?? 0) + 1);
  for (const [k, n] of seen) console.log(`  severity ${k} x${n}`);
  for (const m of messages.filter((m) => m.severity === 0).slice(0, 10)) console.log(`  ${m.pointer}: ${m.message}`);
  failed ||= numErrors > 0;
}
process.exit(failed ? 1 : 0);
