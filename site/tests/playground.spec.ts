import { readFile } from 'node:fs/promises'
import { test, expect, type Page } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { decode, predict, type Training } from '../src/network'

async function openLab(page: Page) {
  await page.goto('./')
  await expect(page.locator('#prediction')).toHaveText('8')
}

test('every gallery image agrees with the exported CUDA probabilities', async ({ request }) => {
  const data: Training = await (await request.get('./run/training.json')).json()
  const raw = await (await request.get('./run/' + data.history.at(-1)!.file)).body()
  const weights = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4)
  for (const sample of data.samples) {
    const predicted = predict(decode(sample), weights)
    const expected = sample.scores.indexOf(Math.max(...sample.scores))
    expect(predicted.winner).toBe(expected)
    sample.scores.forEach((v, d) => expect(predicted.probabilities[d]).toBeCloseTo(v, 4))
  }
})

test('draw a one, erase it and undo the strokes', async ({ page }) => {
  await openLab(page)
  await page.getByRole('button', { name: 'Clear', exact: true }).click()
  await expect(page.locator('#emptyTip')).toBeVisible()
  const rect = (await page.locator('#ink').boundingBox())!
  async function stroke() {
    await page.mouse.move(rect.x + rect.width * 0.55, rect.y + rect.height * 0.18)
    await page.mouse.down()
    await page.mouse.move(rect.x + rect.width * 0.45, rect.y + rect.height * 0.82, { steps: 12 })
    await page.mouse.up()
  }
  await stroke()
  await expect(page.locator('#prediction')).toHaveText('1')
  await page.locator('#erase').click()
  await stroke()
  await expect(page.locator('#emptyTip')).toBeVisible()
  await page.locator('#undo').click()
  await expect(page.locator('#prediction')).toHaveText('1')
  await page.locator('#undo').click()
  await page.locator('#undo').click()
  await expect(page.locator('#prediction')).toHaveText('8')
})

test('sample gallery, tracing, keyboard shortcuts and guide', async ({ page }) => {
  await openLab(page)
  await page.locator('#examples').click()
  await expect(page.locator('#choices button')).toHaveCount(30)
  await page.getByRole('button', { name: 'Missed digits, digit 4' }).press('Enter')
  await expect(page.locator('#prediction')).not.toHaveText('4')
  await page.locator('#scores button').nth(4).click()
  await expect(page.locator('#scores button').nth(4)).toHaveAttribute('aria-pressed', 'true')
  await page.locator('#guideButton').click()
  await expect(page.getByRole('dialog')).toContainText('10,000')
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await page.locator('#undo').click()
  await expect(page.locator('#prediction')).toHaveText('8')
})

test('seek, play, pause and finish all checkpoints', async ({ page }) => {
  await openLab(page)
  const slider = page.locator('#progress')
  await slider.press('Home')
  await expect(page.locator('#accuracy')).toHaveText('11.10%')
  await page.locator('#play').click()
  await expect(page.locator('#step')).toHaveText('Step 1')
  await page.locator('#play').click()
  await expect(page.locator('#play')).toHaveAccessibleName('Play training')
  await page.locator('#play').click()
  await expect(page.locator('#step')).toHaveText('Step 5,628', { timeout: 28000 })
  await expect(page.locator('#accuracy')).toHaveText('98.30%')
  await expect(page.locator('#probability')).toHaveText('84.20%')
})

test('reject a corrupt response and retry the checkpoint', async ({ page }) => {
  await openLab(page)
  await page.route('**/step-0000.f32', (r) => r.fulfill({ body: Buffer.alloc(407080) }), {
    times: 1,
  })
  await page.locator('#progress').press('Home')
  await expect(page.getByRole('alert')).toBeVisible()
  await page.locator('#retry').click()
  await expect(page.locator('#epoch')).toHaveText('0 / 12')
  await expect(page.getByRole('alert')).toHaveCount(0)
})

test('deep link, metric switches, batch selection and JSON download', async ({ page }) => {
  await page.goto('./#benchmarks')
  await expect(page.locator('#measurements')).toContainText('59.08 ms')
  await page.getByRole('button', { name: 'Batch size 32', exact: true }).click()
  await expect(page.locator('#observation')).toContainText('baseline')
  await page.getByRole('button', { name: 'Throughput' }).click()
  await expect(page.locator('#measurements')).toContainText('images/s')
  await page.getByRole('button', { name: 'GPU memory' }).click()
  await expect(page.locator('#measurements > div')).toHaveCount(3)
  await expect(page.locator('#measurements')).toContainText('MiB')
  await page.locator('summary').click()
  await expect(page.locator('details')).toContainText('one thread')
  const pending = page.waitForEvent('download')
  await page.getByText('Download results').click()
  const download = await pending
  expect(JSON.parse(await readFile(await download.path(), 'utf8')).results).toHaveLength(24)
  await page.locator('#labLink').click()
  await expect(page.locator('#prediction')).toHaveText('8')
})

test('screen widths preserve controls, drawing area and both views', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await openLab(page)
  for (const width of [320, 390, 620, 650, 840, 901, 1024, 1366]) {
    await page.setViewportSize({ width, height: 820 })
    const box = await page.locator('#ink').boundingBox()
    const title = await page.locator('#labTitle').boundingBox()
    expect(box!.y).toBeGreaterThan(title!.y + title!.height)
    expect(box!.width).toBeGreaterThan(220)
    await expect(page.locator('#prediction')).toBeVisible()
    expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(width)
    await page.locator('#benchLink').click()
    await expect(page.locator('#plot svg')).toBeVisible()
    expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(width)
    await page.locator('#labLink').click()
    await expect(page.locator('#ink')).toBeVisible()
  }
  expect(errors).toEqual([])
})

test('touch strokes stay on the drawing pad', async ({ browser, baseURL }) => {
  const page = await browser.newPage({
    viewport: { width: 390, height: 830 },
    hasTouch: true,
    isMobile: true,
    baseURL,
  })
  await openLab(page)
  await page.locator('#clear').tap()
  await page.locator('#ink').tap()
  await expect(page.locator('#emptyTip')).toBeHidden()
  await page.locator('#undo').tap()
  await expect(page.locator('#emptyTip')).toBeVisible()
  await page.close()
})

test('automated accessibility checks on the lab, dialogs and benchmarks', async ({ page }) => {
  await openLab(page)
  for (const view of ['lab', 'samples', 'guide', 'bench']) {
    if (view === 'samples') await page.locator('#examples').click()
    if (view === 'guide') await page.locator('#guideButton').click()
    if (view === 'bench') {
      await page.locator('#benchLink').click()
      await expect(page.locator('#measurements')).toBeVisible()
    }
    const report = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze()
    expect
      .soft(
        report.violations.map((v) => [
          v.id,
          v.nodes.slice(0, 2).map((n) => [n.target, n.failureSummary]),
        ]),
        view,
      )
      .toEqual([])
    await page.keyboard.press('Escape')
  }
})
