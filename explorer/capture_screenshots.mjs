#!/usr/bin/env node
/**
 * Capture the tile explorer for a paper. Every PNG is the same viewport
 * (default 1800×1200, a 3:2 frame) times --scale, so the files share one
 * aspect ratio.
 *
 * Start the explorer first, from explorer/:
 *
 *   ./run.sh
 *
 * Install the browser driver once, from explorer/web/:
 *
 *   npm install --no-save playwright-core
 *
 * Then, from explorer/:
 *
 *   node capture_screenshots.mjs
 *   node capture_screenshots.mjs --out ../docs/explorer --scale 2
 *   node capture_screenshots.mjs --only map,tiles
 *   node capture_screenshots.mjs --skip model
 *
 * --only and --skip match the file id (for example "11-predict" or "predict").
 * Prediction, batch scores, and the model diagram use the GPU. The checkpoint
 * is the cv3 U-Net MiT-b2 baseline unless --ckpt points at another file.
 * Segment shows the prompt tools and does not download YOLOE or SAM.
 */

import { createRequire } from 'node:module';
import { access, mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(HERE, 'web', 'package.json'));
const { chromium } = require('playwright-core');

const BASELINE_CKPT = path.join(
  HERE,
  '..',
  'lightning_logs',
  '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
  'checkpoints',
  'best_epoch=29.ckpt',
);

const WIDTH = 1800;
const HEIGHT = 1200;

function flag(name, fallback = '') {
  const index = process.argv.indexOf(name);
  if (index === -1) return fallback;
  return process.argv[index + 1] ?? fallback;
}

function wantedSet(name) {
  const raw = flag(name, '');
  return new Set(raw.split(',').map((part) => part.trim()).filter(Boolean));
}

const url = flag('--url', 'http://127.0.0.1:5173');
const outDir = path.resolve(flag('--out', path.join(HERE, '..', 'docs', 'explorer')));
const scale = Number(flag('--scale', '2'));
const ckpt = path.resolve(flag('--ckpt', BASELINE_CKPT));
const only = wantedSet('--only');
const skip = wantedSet('--skip');

function want(id) {
  if ([...skip].some((part) => id.includes(part))) return false;
  if (only.size === 0) return true;
  return [...only].some((part) => id.includes(part));
}

function wantAny(ids) {
  return ids.some((id) => want(id));
}

const shots = [];
const failures = [];

function pngSize(buffer) {
  return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20) };
}

async function api(pathname, options) {
  const response = await fetch(new URL(pathname, url), options);
  const text = await response.text();
  if (!response.ok) {
    throw new Error(`${pathname} ${response.status}: ${text.slice(0, 400)}`);
  }
  return text ? JSON.parse(text) : null;
}

async function grab(page, id, caption) {
  if (!want(id)) return;
  await page.evaluate(() => document.fonts.ready);
  const file = `${id}.png`;
  const target = path.join(outDir, file);
  await page.screenshot({
    path: target,
    type: 'png',
    fullPage: false,
    animations: 'disabled',
    caret: 'hide',
  });
  const size = pngSize(await readFile(target));
  const ratio = size.width / size.height;
  const expected = WIDTH / HEIGHT;
  if (Math.abs(ratio - expected) > 0.001) {
    throw new Error(`${file} is ${size.width}×${size.height}, not ${WIDTH}:${HEIGHT}`);
  }
  shots.push({ file, caption, width: size.width, height: size.height });
  console.log(`saved ${file}  ${size.width}×${size.height}  ${caption}`);
}

async function waitForGrid(page) {
  await page.waitForFunction(() => {
    const pane = document.querySelector('.tiles-pane');
    if (!pane) return false;
    if (pane.querySelector('.empty')) return true;
    const cells = pane.querySelectorAll('.cell');
    if (!cells.length || pane.querySelector('.mosaic.loading')) return false;
    return [...pane.querySelectorAll('.cell img')].every((img) => img.complete && img.naturalWidth > 0);
  }, null, { timeout: 90000 });
}

async function layer(page, name) {
  await page.locator('.filters').getByRole('group', { name: 'Label colours' }).getByRole('button', { name, exact: true }).click();
  await waitForGrid(page);
}

async function closeDrawer(page) {
  const drawer = page.locator('aside.drawer');
  if (await drawer.count() === 0) return;
  await drawer.locator('button.close').click();
  await drawer.waitFor({ state: 'detached' });
}

async function openHero(page, tileId) {
  await page.getByRole('tab', { name: 'Tiles', exact: true }).click();
  const reset = page.getByRole('button', { name: 'Reset filters' });
  if (await reset.isEnabled()) {
    await reset.click();
    await waitForGrid(page);
  }
  const cell = page.locator('.tiles-pane .cell', {
    has: page.locator(`img[src="/thumbs/${tileId}.webp"]`),
  });
  await cell.waitFor({ timeout: 60000 });
  await cell.click();
  await page.locator('aside.drawer h2').waitFor();
  await page.waitForFunction(() => {
    const img = document.querySelector('aside.drawer img.photo');
    return img && img.complete && img.naturalWidth > 0;
  }, null, { timeout: 60000 });
}

async function waitForMap(page) {
  await page.waitForFunction(() => {
    const img = document.querySelector('.map img.overview:not(.mask)');
    const meta = document.querySelector('.map-meta');
    const placing = meta && /Placing tiles/.test(meta.textContent || '');
    return img && !img.classList.contains('parked') && img.complete && img.naturalWidth > 0 && !placing;
  }, null, { timeout: 180000 });
  const mask = page.locator('.map img.overview.mask');
  if (await mask.count()) {
    await page.waitForFunction(() => {
      const img = document.querySelector('.map img.overview.mask');
      return !img || (img.complete && (img.naturalWidth > 0 || img.classList.contains('parked')));
    }, null, { timeout: 60000 }).catch(() => {});
  }
}

async function section(name, fn) {
  try {
    await fn();
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    console.error(`\n${name} failed: ${message}\n`);
    failures.push({ section: name, error: message });
    try {
      await pageScreenshotError(name);
    } catch {
      /* the page may already be gone */
    }
    await recover();
  }
}

let page;

async function pageScreenshotError(name) {
  if (!page) return;
  const target = path.join(outDir, `_error-${name}.png`);
  await page.screenshot({ path: target, type: 'png', fullPage: false });
  console.error(`saved ${path.basename(target)}`);
}

async function recover() {
  if (!page) return;
  await page.keyboard.press('Escape').catch(() => {});
  const close = page.locator('aside.drawer button.close');
  if (await close.count()) {
    await close.click().catch(() => {});
    await page.locator('aside.drawer').waitFor({ state: 'detached', timeout: 5000 }).catch(() => {});
  }
}

async function scoreTiles(tileIds) {
  console.log(`scoring ${tileIds.length} tiles with ${path.basename(path.dirname(path.dirname(ckpt)))} …`);
  const body = await api('/api/batch/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ckpt, tile_ids: tileIds }),
    signal: AbortSignal.timeout(12 * 60 * 1000),
  });
  for (const tile of body.tiles ?? []) {
    const f1 = tile.metrics?.f1_species;
    const score = typeof f1 === 'number' ? f1.toFixed(3) : tile.error || 'no score';
    console.log(`  ${tile.tile_id}  F1 ${score}`);
  }
  return body;
}

async function main() {
  if (!Number.isFinite(scale) || scale <= 0) {
    throw new Error('--scale must be a positive number');
  }
  await mkdir(outDir, { recursive: true });
  await api('/api/facets');

  const catalog = await api('/api/tiles?fold=cv3&role=train&labelled=true&sort=label_m2&limit=6');
  const hero = catalog.tiles?.[0];
  if (!hero) throw new Error('The cv3 train split has no labelled tile to open.');
  const tileIds = catalog.tiles.map((tile) => tile.tile_id);
  console.log(`hero tile ${hero.tile_id}  ${hero.site_name}_${hero.flight}  ${hero.label_m2?.toFixed?.(1) ?? hero.label_m2} m²`);

  const needsScores = wantAny([
    '11-predict', '12-predict-compare', '13-predict-agreement', '14-predict-importance',
    '17-batch', '18-batch-results',
  ]);
  let scored = false;
  async function ensureScores() {
    if (!needsScores || scored) return;
    scored = true;
    await scoreTiles(tileIds);
  }

  const browser = await chromium.launch({
    channel: 'chrome',
    headless: true,
    args: ['--disable-dev-shm-usage', '--hide-scrollbars'],
  });
  const context = await browser.newContext({
    viewport: { width: WIDTH, height: HEIGHT },
    deviceScaleFactor: scale,
    reducedMotion: 'reduce',
    locale: 'en-GB',
  });
  page = await context.newPage();
  page.setDefaultTimeout(30000);

  try {
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.getByRole('tab', { name: 'Tiles', exact: true }).waitFor();
    await page.evaluate(() => document.fonts.ready);
    await waitForGrid(page);

    await section('tiles', async () => {
      if (!wantAny(['01-tiles', '02-tiles-stage', '03-tiles-species', '04-tiles-fold'])) return;
      await grab(page, '01-tiles', 'Tile grid for cv3 train, with species masks, filters, and labelled area.');
      await layer(page, 'Stage');
      await grab(page, '02-tiles-stage', 'The same grid coloured by phenology instead of species.');
      await layer(page, 'Species');
      await page.locator('.filters .species:not(.stages) button:not(.op)').first().click();
      await waitForGrid(page);
      await grab(page, '03-tiles-species', 'The grid filtered to one species.');
      const reset = page.getByRole('button', { name: 'Reset filters' });
      if (await reset.isEnabled()) {
        await reset.click();
        await waitForGrid(page);
      }
      await page.getByRole('button', { name: 'How this fold is split' }).click();
      await page.getByRole('dialog', { name: 'How this fold is split' }).waitFor();
      await grab(page, '04-tiles-fold', 'How the open fold splits sites into train, validation, test, and unused.');
      await page.keyboard.press('Escape');
    });

    await section('tile', async () => {
      if (!wantAny(['05-tile', '06-tile-stage', '07-tile-zoom', '08-vision', '09-segment', '10-segment-sam', '11-predict', '12-predict-compare', '13-predict-agreement', '14-predict-importance'])) {
        return;
      }
      await openHero(page, hero.tile_id);
      await grab(page, '05-tile', `Open tile ${hero.site_name}_${hero.flight}: orthophoto, species mask, and the other flights of that site.`);
      await page.locator('aside.drawer').getByRole('group', { name: 'Label colours' }).getByRole('button', { name: 'Stage', exact: true }).click();
      await page.waitForTimeout(200);
      await grab(page, '06-tile-stage', 'The same tile with non-flowering, flowering, and fruiting colours.');
      await page.locator('aside.drawer').getByRole('group', { name: 'Label colours' }).getByRole('button', { name: 'Species', exact: true }).click();
      await page.getByRole('button', { name: 'Enlarge orthophoto' }).click();
      await page.getByRole('dialog', { name: 'Orthophoto' }).waitFor();
      await page.getByText('Loading a sharper view').waitFor({ state: 'hidden', timeout: 90000 }).catch(() => {});
      await page.waitForFunction(() => {
        const img = document.querySelector('.lightbox img.photo');
        return img && img.complete && img.naturalWidth > 256;
      }, null, { timeout: 90000 });
      await grab(page, '07-tile-zoom', 'The orthophoto enlarged, with the label opacity control.');
      await page.locator('.lightbox button.done').click();
      await page.locator('.lightbox').waitFor({ state: 'detached' });
    });

    await section('vision', async () => {
      if (!want('08-vision')) return;
      await page.getByRole('tab', { name: 'Vision', exact: true }).click();
      await page.getByRole('button', { name: 'Choose a filter…' }).click();
      await page.getByRole('option', { name: 'CLAHE', exact: true }).click();
      await page.getByText('1. CLAHE').waitFor();
      await page.waitForFunction(() => {
        const img = document.querySelector('aside.drawer img.base');
        const waiting = [...document.querySelectorAll('aside.drawer .wait')].some((node) => node.textContent?.includes('Rendering'));
        return img && img.complete && img.naturalWidth > 0 && !waiting;
      }, null, { timeout: 90000 });
      const wipe = page.getByRole('slider', { name: 'Compare original and filtered preview' });
      await wipe.evaluate((input) => {
        input.value = '58';
        input.dispatchEvent(new Event('input', { bubbles: true }));
        input.dispatchEvent(new Event('change', { bubbles: true }));
      });
      await page.waitForTimeout(150);
      await grab(page, '08-vision', 'CLAHE on the tile preview, split against the original, with the gray-value histogram.');
    });

    await section('segment', async () => {
      if (!wantAny(['09-segment', '10-segment-sam'])) return;
      await page.getByRole('tab', { name: 'Segment', exact: true }).click();
      await page.waitForFunction(() => {
        const img = document.querySelector('aside.drawer img.base');
        const waiting = [...document.querySelectorAll('aside.drawer .wait')].some((node) => node.textContent?.includes('Rendering'));
        return img && img.complete && img.naturalWidth > 0 && !waiting;
      }, null, { timeout: 90000 });
      await page.getByRole('button', { name: /plant|shrub|tree|flower/i }).first().waitFor({ timeout: 15000 }).catch(() => {});
      await grab(page, '09-segment', 'Zero-shot text prompts for YOLOE. No mask is requested, so the model is not downloaded.');
      await page.locator('aside.drawer').getByRole('combobox', { name: 'Model' }).selectOption('sam2.1-t');
      await page.getByRole('group', { name: 'SAM prompt' }).waitFor();
      await grab(page, '10-segment-sam', 'SAM 2.1 prompts: include and exclude points and regions.');
    });

    await closeDrawer(page);

    await section('map', async () => {
      if (!wantAny(['15-map', '16-map-runs'])) return;
      await page.getByRole('tab', { name: 'Map', exact: true }).click();
      const site = page.getByRole('combobox', { name: 'Site' });
      await site.waitFor();
      const values = await site.locator('option').evaluateAll((options) => options.map((option) => option.value));
      const preferred = ['Aarau_1', 'Aarau', 'Volketswil'].find((value) => values.includes(value)) || values[0];
      if (preferred) await site.selectOption(preferred);
      await waitForMap(page);
      await page.getByRole('button', { name: 'Fit map to screen' }).click();
      await page.waitForTimeout(400);
      await page.locator('aside.map-key').waitFor();
      await grab(page, '15-map', 'One flight stitched from its tiles, coloured by the fold role, with the species legend.');
      if (!want('16-map-runs')) return;
      await page.getByRole('checkbox', { name: 'Show runs' }).check();
      const run = page.locator('aside.map-runs button.map-run').first();
      await run.waitFor({ timeout: 60000 });
      await run.click();
      await page.waitForFunction(() => {
        const status = document.querySelector('.run-status');
        const text = status?.textContent || '';
        return text.includes('Rebuilt from config') || (text && !text.includes('Rebuilding'));
      }, null, { timeout: 180000 });
      await waitForMap(page);
      await page.getByRole('button', { name: 'Fit map to screen' }).click();
      await page.waitForTimeout(400);
      await grab(page, '16-map-runs', 'A training run on the map: labelled train tiles, background tiles, and validation.');
    });

    await section('runs', async () => {
      if (!wantAny(['19-runs', '20-runs-wandb', '21-fewshot', '22-fewshot-plan'])) return;
      await page.getByRole('tab', { name: 'Runs', exact: true }).click();
      await page.getByRole('heading', { name: 'New run' }).waitFor();
      await page.getByRole('heading', { name: 'GPU' }).waitFor();
      await page.locator('.runs').evaluate((node) => {
        node.scrollTop = 0;
      });
      await grab(page, '19-runs', 'A new training job beside the GPU readout and the queue.');
      if (want('20-runs-wandb')) {
        // The job form is already in 19-runs. Hide it here so the run table fills the frame.
        await page.locator('.runs .top').evaluate((node) => {
          node.style.display = 'none';
        });
        await page.locator('.runs').evaluate((node) => {
          node.scrollTop = 0;
        });
        await page.locator('.runs table tbody tr').first().waitFor({ timeout: 20000 }).catch(() => {});
        await page.waitForTimeout(200);
        await grab(page, '20-runs-wandb', 'Recent Weights & Biases runs and their species F1.');
        await page.locator('.runs').evaluate((node) => {
          node.scrollTop = 0;
        });
      }
      if (!wantAny(['21-fewshot', '22-fewshot-plan'])) return;
      await page.getByRole('tab', { name: 'Few-shot', exact: true }).click();
      const flight = page.getByRole('combobox', { name: 'Training flight' });
      await page.waitForFunction(() => {
        const box = [...document.querySelectorAll('label')].find((label) => (label.textContent || '').includes('Training flight'))?.querySelector('select');
        return box && [...box.options].some((option) => option.value && !option.disabled);
      }, null, { timeout: 60000 });
      const value = await flight.evaluate((box) => [...box.options].find((option) => option.value && !option.disabled)?.value || '');
      if (value) await flight.selectOption(value);
      await grab(page, '21-fewshot', 'Few-shot setup: the new species, the training flight, and joint or two-stage training.');
      if (!want('22-fewshot-plan')) return;
      await page.getByRole('button', { name: 'Show plan' }).click();
      await page.locator('.plan h2').waitFor({ timeout: 60000 });
      await page.locator('.runs').evaluate((node) => {
        node.scrollTop = 0;
      });
      await page.waitForTimeout(200);
      await grab(page, '22-fewshot-plan', 'The few-shot plan: which flights train the new species, which are replayed, and which are held out.');
    });

    await section('predict', async () => {
      if (!wantAny(['11-predict', '12-predict-compare', '13-predict-agreement', '14-predict-importance'])) return;
      await ensureScores();
      await openHero(page, hero.tile_id);
      await page.getByRole('tab', { name: 'Predict', exact: true }).click();
      const needle = path.basename(path.dirname(path.dirname(ckpt))).split('_').slice(0, 2).join('_');
      await page.getByPlaceholder('Search runs').fill(needle);
      const option = page.locator('#checkpoint-list [role="option"]').filter({ hasText: 'best_epoch' }).first();
      await option.waitFor({ timeout: 60000 });
      await option.click();
      const run = page.locator('aside.drawer button.run');
      await page.waitForFunction(() => {
        const button = document.querySelector('aside.drawer button.run');
        return button && !button.disabled && /Re-run|Run/.test(button.textContent || '');
      }, null, { timeout: 120000 });
      const label = ((await run.innerText()) || '').replace(/\s+/g, ' ').trim();
      if (label === 'Run') {
        console.log('no saved prediction yet; running the checkpoint…');
        await run.click();
      }
      await page.locator('aside.drawer .predicting').waitFor({ state: 'hidden', timeout: 360000 }).catch(() => {});
      await page.waitForFunction(() => {
        const img = document.querySelector('aside.drawer img.mask.pred');
        return img && img.complete && img.naturalWidth > 0;
      }, null, { timeout: 360000 });
      await page.getByRole('group', { name: 'Prediction view' }).getByRole('button', { name: 'Prediction', exact: true }).click();
      await grab(page, '11-predict', 'A trained checkpoint drawn on the tile, with its species F1.');
      await page.getByRole('group', { name: 'Prediction view' }).getByRole('button', { name: 'Compare', exact: true }).click();
      await page.locator('aside.drawer .seam').waitFor();
      await grab(page, '12-predict-compare', 'A wipe between the prediction and the label mask.');
      const agreement = page.getByRole('button', { name: 'Agreement', exact: true });
      await page.waitForFunction(() => {
        const button = [...document.querySelectorAll('button')].find((node) => node.textContent?.trim() === 'Agreement');
        return button && !button.disabled;
      }, null, { timeout: 60000 });
      await agreement.click();
      await page.waitForTimeout(200);
      await grab(page, '13-predict-agreement', 'Agreement: a fill matches the label, a white edge is extra, an outline was missed.');
      const importance = page.getByRole('group', { name: 'Prediction view' }).getByRole('button', { name: 'Importance', exact: true });
      if (want('14-predict-importance') && !(await importance.isEnabled())) {
        console.log('importance was not in the saved prediction; re-running with Grad-CAM…');
        await page.locator('aside.drawer button.run').click();
        await page.locator('aside.drawer .predicting').waitFor({ state: 'hidden', timeout: 360000 }).catch(() => {});
      }
      if (await importance.isEnabled()) {
        await importance.click();
        await page.waitForFunction(() => {
          const img = document.querySelector('aside.drawer img.mask.importance');
          return img && img.complete && img.naturalWidth > 0;
        }, null, { timeout: 180000 });
        await grab(page, '14-predict-importance', 'Grad-CAM over the encoder features that raised the predicted class.');
      } else if (want('14-predict-importance')) {
        console.log('importance view stayed disabled; skipped 14-predict-importance');
      }
    });

    await closeDrawer(page);

    await section('batch', async () => {
      if (!wantAny(['17-batch', '18-batch-results'])) return;
      await ensureScores();
      await page.getByRole('tab', { name: 'Batch', exact: true }).click();
      const panel = page.locator('section[aria-label="Prediction options"]');
      await panel.locator('select').first().selectOption(ckpt);
      await panel.getByRole('combobox', { name: 'CV role' }).selectOption('train');
      await page.waitForFunction(() => {
        const mosaic = document.querySelector('.batch .mosaic');
        if (!mosaic || mosaic.classList.contains('loading')) return false;
        const img = mosaic.querySelector('.cell img');
        return img && img.complete && img.naturalWidth > 0;
      }, null, { timeout: 180000 });
      await grab(page, '17-batch', 'Batch prediction: the checkpoint, the tile filter, and the run controls.');
      await page.getByRole('button', { name: 'Prediction options' }).click();
      await page.getByRole('button', { name: 'Filter options' }).click();
      await page.locator('.batch .cell img.mask').first().waitFor({ timeout: 30000 }).catch(() => {});
      await page.waitForTimeout(200);
      await grab(page, '18-batch-results', 'Species scores for the scored tiles, and the prediction overlay on each thumbnail.');
    });

    await section('model', async () => {
      if (!want('23-model')) return;
      await page.getByRole('tab', { name: 'Model', exact: true }).click();
      await page.locator('.arch').waitFor({ timeout: 280000 });
      await page.waitForFunction(() => {
        const img = document.querySelector('.arch img');
        return img && img.complete && img.naturalWidth > 0;
      }, null, { timeout: 60000 });
      await page.locator('.arch-scroll').evaluate((node) => {
        const arch = node.querySelector('.arch');
        if (!arch) return;
        const fit = Math.min(1, node.clientWidth / arch.offsetWidth);
        arch.style.transformOrigin = 'top left';
        arch.style.transform = `scale(${fit})`;
      });
      await grab(page, '23-model', 'The checkpoint traced on one tile: each block, what it saw, and the species scores.');
    });

    await section('extra', async () => {
      const ids = [
        '24-tiles-flowering', '25-tile-class', '26-vision-edges', '27-segment-marks',
        '28-predict-labels', '29-predict-spotlight', '30-map-species', '31-batch-agreement',
        '32-model-features', '33-model-scores', '34-model-decision', '35-fewshot-two-stage',
      ];
      if (!wantAny(ids)) return;

      if (want('24-tiles-flowering')) {
        await page.getByRole('tab', { name: 'Tiles', exact: true }).click();
        const reset = page.getByRole('button', { name: 'Reset filters' });
        if (await reset.isEnabled()) {
          await reset.click();
          await waitForGrid(page);
        }
        await page.locator('.filters .species.stages').getByRole('button', { name: 'flowering', exact: true }).click();
        await waitForGrid(page);
        await grab(page, '24-tiles-flowering', 'Tiles that still have flowering pixels, kept by the stage filter.');
        if (await reset.isEnabled()) await reset.click();
      }

      const drawerShots = ['25-tile-class', '26-vision-edges', '27-segment-marks', '28-predict-labels', '29-predict-spotlight'];
      if (wantAny(drawerShots)) {
        await openHero(page, hero.tile_id);
        if (want('25-tile-class')) {
          await page.getByRole('tab', { name: 'Tile', exact: true }).click();
          const species = page.locator('aside.drawer .legend button').filter({ has: page.locator('.binomial') }).first();
          await species.click();
          const note = page.getByRole('button', { name: 'What the grey and yellow marks mean' });
          if (await note.count()) await note.click();
          await page.waitForTimeout(200);
          await grab(page, '25-tile-class', 'One class held on the tile, with the note for unlabelled and uncertain pixels.');
        }
        if (want('26-vision-edges')) {
          await page.getByRole('tab', { name: 'Vision', exact: true }).click();
          await page.getByRole('button', { name: 'Choose a filter…' }).click();
          await page.getByRole('option', { name: 'Canny', exact: true }).click();
          await page.getByText('1. Canny').waitFor();
          await page.waitForFunction(() => {
            const img = document.querySelector('aside.drawer img.base');
            const waiting = [...document.querySelectorAll('aside.drawer .wait')].some((node) => node.textContent?.includes('Rendering'));
            return img && img.complete && img.naturalWidth > 0 && !waiting;
          }, null, { timeout: 90000 });
          await page.getByRole('slider', { name: 'Compare original and filtered preview' }).evaluate((input) => {
            input.value = '55';
            input.dispatchEvent(new Event('input', { bubbles: true }));
          });
          const labels = page.locator('aside.drawer').getByRole('slider', { name: 'Labels' });
          if (await labels.count()) {
            await labels.evaluate((input) => {
              input.value = '0';
              input.dispatchEvent(new Event('input', { bubbles: true }));
            });
          }
          await grab(page, '26-vision-edges', 'Canny edges on the preview, split against the original photo.');
        }
        if (want('27-segment-marks')) {
          await page.getByRole('tab', { name: 'Segment', exact: true }).click();
          await page.locator('aside.drawer').getByRole('combobox', { name: 'Model' }).selectOption('sam2.1-t');
          await page.getByRole('group', { name: 'SAM prompt' }).waitFor();
          await page.waitForFunction(() => {
            const img = document.querySelector('aside.drawer img.base');
            return img && img.complete && img.naturalWidth > 0;
          }, null, { timeout: 90000 });
          const point = page.getByRole('button', { name: 'Add a point' });
          const box = await point.boundingBox();
          await page.mouse.click(box.x + box.width * 0.42, box.y + box.height * 0.38);
          await page.getByRole('button', { name: 'Exclude point' }).click();
          await page.mouse.click(box.x + box.width * 0.7, box.y + box.height * 0.72);
          await page.getByRole('button', { name: 'Include region' }).click();
          const draw = page.getByRole('button', { name: 'Draw a region' });
          const region = await draw.boundingBox();
          await page.mouse.move(region.x + region.width * 0.48, region.y + region.height * 0.32);
          await page.mouse.down();
          await page.mouse.move(region.x + region.width * 0.75, region.y + region.height * 0.58, { steps: 8 });
          await page.mouse.up();
          await page.locator('aside.drawer li').filter({ hasText: 'Include region' }).waitFor();
          await grab(page, '27-segment-marks', 'SAM prompts placed on the tile: an include point, an exclude point, and a region.');
        }
        if (wantAny(['28-predict-labels', '29-predict-spotlight'])) {
          await ensureScores();
          await page.getByRole('tab', { name: 'Predict', exact: true }).click();
          const needle = path.basename(path.dirname(path.dirname(ckpt))).split('_').slice(0, 2).join('_');
          await page.getByPlaceholder('Search runs').fill(needle);
          const option = page.locator('#checkpoint-list [role="option"]').filter({ hasText: 'best_epoch' }).first();
          await option.waitFor({ timeout: 60000 });
          await option.click();
          await page.locator('aside.drawer .predicting').waitFor({ state: 'hidden', timeout: 120000 }).catch(() => {});
          if (want('28-predict-labels')) {
            await page.getByRole('group', { name: 'Prediction view' }).getByRole('button', { name: 'Labels', exact: true }).click();
            await page.waitForTimeout(200);
            await grab(page, '28-predict-labels', 'The label mask on its own, beside the checkpoint that will be compared with it.');
          }
          if (want('29-predict-spotlight')) {
            const importance = page.getByRole('group', { name: 'Prediction view' }).getByRole('button', { name: 'Importance', exact: true });
            if (await importance.isEnabled()) {
              await importance.click();
              await page.getByRole('button', { name: 'Spotlight', exact: true }).click();
              await page.waitForFunction(() => {
                const img = document.querySelector('aside.drawer img.mask.importance');
                return img && img.complete && img.naturalWidth > 0;
              }, null, { timeout: 60000 });
              await grab(page, '29-predict-spotlight', 'The same Grad-CAM drawn as a spotlight over the orthophoto.');
            }
          }
        }
        await closeDrawer(page);
      }

      if (want('30-map-species')) {
        await page.getByRole('tab', { name: 'Map', exact: true }).click();
        const site = page.getByRole('combobox', { name: 'Site' });
        await site.waitFor();
        const values = await site.locator('option').evaluateAll((options) => options.map((option) => option.value));
        const preferred = ['Olten_1', 'Olten', 'Aarau_1'].find((value) => values.includes(value)) || values[0];
        if (preferred) await site.selectOption(preferred);
        const labelledFlight = page.getByRole('button', { name: /6 Sep 2024/ });
        if (await labelledFlight.count()) await labelledFlight.click();
        await page.getByRole('checkbox', { name: 'Show labels' }).check();
        await page.getByRole('checkbox', { name: 'Color roles' }).uncheck();
        await waitForMap(page);
        await page.getByRole('button', { name: 'Fit map to screen' }).click();
        await page.waitForTimeout(400);
        const placed = await api(`/api/mosaic?site=${encodeURIComponent(preferred)}&flight=2&fold=cv3`);
        const spot = placed.tiles.find((tile) => tile.tile_id === hero.tile_id)
          ?? placed.tiles.find((tile) => tile.labelled);
        if (spot) {
          const world = await page.locator('.map .world').boundingBox();
          if (world) {
            const x = world.x + ((spot.col + 0.5) / placed.ncols) * world.width;
            const y = world.y + ((spot.row + 0.5) / placed.nrows) * world.height;
            await page.mouse.move(x, y);
            for (let step = 0; step < 9; step += 1) {
              await page.mouse.wheel(0, -160);
              await page.waitForTimeout(60);
            }
          }
        }
        await page.waitForFunction(() => {
          const img = document.querySelector('.map .chunk img.mask, .map img.overview.mask');
          return img && img.complete && img.naturalWidth > 0;
        }, null, { timeout: 60000 }).catch(() => {});
        await page.waitForTimeout(500);
        await grab(page, '30-map-species', 'Zoomed into a labelled part of the flight, with species masks and fold colours off.');
      }

      if (want('31-batch-agreement')) {
        await ensureScores();
        await page.getByRole('tab', { name: 'Batch', exact: true }).click();
        const panel = page.locator('section[aria-label="Prediction options"]');
        const select = panel.locator('select').first();
        await select.waitFor();
        for (let attempt = 0; attempt < 8; attempt += 1) {
          await select.selectOption(ckpt);
          await page.waitForTimeout(400);
          if (await select.inputValue() === ckpt) break;
        }
        await panel.getByRole('combobox', { name: 'CV role' }).selectOption('train');
        await page.getByRole('button', { name: 'Predicted', exact: true }).click();
        await page.getByRole('group', { name: 'Overlay' }).getByRole('button', { name: 'Agreement', exact: true }).click();
        await page.waitForFunction(() => {
          const img = document.querySelector('.batch .cell img.mask');
          return img && img.complete && img.naturalWidth > 0;
        }, null, { timeout: 120000 });
        const options = page.getByRole('button', { name: 'Prediction options' });
        if (await options.getAttribute('aria-expanded') === 'true') await options.click();
        const filters = page.getByRole('button', { name: 'Filter options' });
        if (await filters.getAttribute('aria-expanded') === 'true') await filters.click();
        await grab(page, '31-batch-agreement', 'Only the scored tiles, with agreement drawn on each thumbnail.');
      }

      if (wantAny(['32-model-features', '33-model-scores', '34-model-decision'])) {
        await page.getByRole('tab', { name: 'Model', exact: true }).click();
        await page.locator('.arch [role="tab"]').first().waitFor({ timeout: 280000 });
        async function openBlock(text, heading) {
          await page.locator('.arch-scroll').evaluate((node) => {
            node.style.display = '';
          });
          await page.locator('.arch [role="tab"]').filter({ hasText: text }).first().click();
          await page.getByRole('heading', { name: heading }).waitFor();
          await page.waitForFunction(() => {
            const imgs = [...document.querySelectorAll('section.inspect img')];
            return imgs.length > 0 && imgs.every((img) => img.complete && img.naturalWidth > 0);
          }, null, { timeout: 60000 });
          await page.locator('.arch-scroll').evaluate((node) => {
            node.style.display = 'none';
          });
          await page.locator('.model-page').evaluate((node) => {
            node.scrollTop = 0;
          });
        }
        if (want('32-model-features')) {
          await openBlock('Fine detail', 'Fine detail');
          await page.getByRole('button', { name: 'Show the grid' }).click().catch(() => {});
          await grab(page, '32-model-features', 'One encoder block: the photo beside the pixels the model treats as alike.');
        }
        if (want('33-model-scores')) {
          await openBlock('Species scores', 'A score for every species');
          const probe = page.getByRole('application', { name: /Species confidence/ });
          const probeBox = await probe.boundingBox();
          if (probeBox) await page.mouse.click(probeBox.x + probeBox.width * 0.45, probeBox.y + probeBox.height * 0.4);
          await page.waitForTimeout(200);
          await grab(page, '33-model-scores', 'A confidence map for each species, with one pixel pinned.');
        }
        if (want('34-model-decision')) {
          await openBlock('Winning species', 'The winning species');
          await page.getByRole('group', { name: 'Map display' }).getByRole('button', { name: 'Both', exact: true }).click();
          await grab(page, '34-model-decision', 'The winning species at each pixel, shown together with the label.');
        }
      }

      if (want('35-fewshot-two-stage')) {
        await page.getByRole('tab', { name: 'Runs', exact: true }).click();
        await page.getByRole('tab', { name: 'Few-shot', exact: true }).click();
        const flight = page.getByRole('combobox', { name: 'Training flight' });
        await page.waitForFunction(() => {
          const box = [...document.querySelectorAll('label')].find((label) => (label.textContent || '').includes('Training flight'))?.querySelector('select');
          return box && [...box.options].some((option) => option.value && !option.disabled);
        }, null, { timeout: 60000 });
        const value = await flight.evaluate((box) => [...box.options].find((option) => option.value && !option.disabled)?.value || '');
        if (value) await flight.selectOption(value);
        await page.getByRole('radio', { name: 'Two-stage' }).check();
        await page.getByRole('heading', { name: 'Fine-tune', exact: true }).scrollIntoViewIfNeeded().catch(() => {});
        await grab(page, '35-fewshot-two-stage', 'Two-stage few-shot: a five-species base, then fine-tuning on the new species.');
      }
    });
  } finally {
    await browser.close();
  }

  let previous = { shots: [] };
  try {
    previous = JSON.parse(await readFile(path.join(outDir, 'manifest.json'), 'utf8'));
  } catch {
    /* first capture */
  }
  const byFile = new Map((previous.shots ?? []).filter((shot) => shot.file).map((shot) => [shot.file, shot]));
  for (const shot of shots) byFile.set(shot.file, shot);
  const merged = [];
  for (const shot of [...byFile.values()].sort((a, b) => a.file.localeCompare(b.file))) {
    try {
      await access(path.join(outDir, shot.file));
      merged.push(shot);
    } catch {
      /* dropped screenshot */
    }
  }
  const manifest = {
    aspect_ratio: '3:2',
    viewport: { width: WIDTH, height: HEIGHT, device_scale_factor: scale },
    checkpoint: ckpt,
    hero_tile: hero.tile_id,
    shots: merged,
    failures,
  };
  await writeFile(path.join(outDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(`\n${merged.length} screenshots in ${outDir}`);
  if (failures.length) {
    console.error(`${failures.length} section(s) failed. See _error-*.png`);
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
