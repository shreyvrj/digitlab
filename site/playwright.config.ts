import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'tests',
  workers: 2,
  timeout: 35000,
  use: {
    baseURL: process.env.BASE_URL || 'http://127.0.0.1:4184/',
    launchOptions: { executablePath: process.env.CHROMIUM_PATH },
    screenshot: 'only-on-failure',
  },
  webServer: process.env.BASE_URL
    ? undefined
    : {
        command: 'npm run preview -- --port 4184 --host 127.0.0.1 --strictPort',
        url: 'http://127.0.0.1:4184/',
      },
})
