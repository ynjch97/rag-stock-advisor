import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
    testDir: './tests',
    outputDir: './playwright-results',
    fullyParallel: false,
    workers: 1,
    use: {
        baseURL: process.env.CHAT_BASE_URL || 'http://127.0.0.1:8000',
        channel: 'chrome',
        screenshot: 'only-on-failure',
    },
    projects: [
        { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 1000 } } },
        { name: 'mobile', use: { ...devices['iPhone 13'], defaultBrowserType: 'chromium' } },
    ],
});
