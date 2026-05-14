#!/usr/bin/env node

import { readdir, readFile, stat, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(scriptDir, '..');
const sourcePath = path.join(rootDir, 'gallery.html');
const outputPath = path.join(rootDir, 'index.html');
const assetManifestStartMarker = '    // __ASSET_MANIFEST_START__';
const assetManifestEndMarker = '    // __ASSET_MANIFEST_END__';
const staticFileSizesStartMarker = '    // __STATIC_FILE_SIZES_START__';
const staticFileSizesEndMarker = '    // __STATIC_FILE_SIZES_END__';
const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

function isAssetFile(name, ext) {
  return path.extname(name).toLowerCase() === ext;
}

function formatList(files) {
  if (!files.length) return '[]';
  const lines = files.map((file) => `        ${JSON.stringify(file)}`);
  return `[\n${lines.join(',\n')}\n      ]`;
}

function buildManifestBlock(wrlFiles, pngFiles) {
  return `${assetManifestStartMarker}
    const ASSET_MANIFEST = {
      wrl: ${formatList(wrlFiles)},
      png: ${formatList(pngFiles)}
    };
${assetManifestEndMarker}`;
}

function formatFileSizeMap(fileSizes) {
  const entries = Object.entries(fileSizes);
  if (!entries.length) return '{}';
  const lines = entries.map(([file, size]) => `      ${JSON.stringify(file)}: ${size}`);
  return `{\n${lines.join(',\n')}\n    }`;
}

function buildFileSizesBlock(fileSizes) {
  return `${staticFileSizesStartMarker}
    const STATIC_FILE_SIZES = ${formatFileSizeMap(fileSizes)};
${staticFileSizesEndMarker}`;
}

function replaceBlock(template, startMarker, endMarker, block) {
  const start = template.indexOf(startMarker);
  const end = template.indexOf(endMarker);
  if (start === -1 || end === -1 || end < start) {
    throw new Error(`gallery.html is missing generated block markers: ${startMarker.trim()} / ${endMarker.trim()}`);
  }

  return [
    template.slice(0, start),
    block,
    template.slice(end + endMarker.length)
  ].join('');
}

async function buildFileSizes(files) {
  const entries = await Promise.all(files.map(async (file) => {
    const info = await stat(path.join(rootDir, file));
    return [file, info.size];
  }));
  return Object.fromEntries(entries);
}

const dirents = await readdir(rootDir, { withFileTypes: true });
const files = dirents
  .filter((dirent) => dirent.isFile())
  .map((dirent) => dirent.name)
  .sort(collator.compare);

const wrlFiles = files.filter((name) => isAssetFile(name, '.wrl'));
const pngFiles = files.filter((name) => isAssetFile(name, '.png'));
const wrlFileSizes = await buildFileSizes(wrlFiles);
const template = await readFile(sourcePath, 'utf8');
const manifestBlock = buildManifestBlock(wrlFiles, pngFiles);
const fileSizesBlock = buildFileSizesBlock(wrlFileSizes);
const indexHtml = replaceBlock(
  replaceBlock(template, assetManifestStartMarker, assetManifestEndMarker, manifestBlock),
  staticFileSizesStartMarker,
  staticFileSizesEndMarker,
  fileSizesBlock
);

await writeFile(outputPath, indexHtml);

console.log(`Generated index.html from gallery.html`);
console.log(`Added ${wrlFiles.length} WRL files and ${pngFiles.length} PNG files`);
console.log(`Added file sizes for ${wrlFiles.length} WRL files`);
