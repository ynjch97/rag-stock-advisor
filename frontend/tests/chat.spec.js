import { test, expect } from '@playwright/test';

test.beforeEach(async ({ page }) => {
    // 모든 채팅 API는 테스트에서 가로채며 실제 유료 workflow는 실행하지 않는다.
    await page.route('**/api/chat', route => route.fulfill({
        json: { status: 'completed', answer: '## 분석 결과\n\n**삼성전자**의 주가와 뉴스를 확인했습니다.' },
    }));
    await page.route('**/api/chat/*/stop', route => route.fulfill({ json: { status: 'stopped' } }));
    await page.goto('/');
});

test('empty, active and completed states with Markdown', async ({ page }, testInfo) => {
    const send = page.getByRole('button', { name: '질문 전송' });
    await expect(send).toBeDisabled();
    await expect(send).toHaveCSS('background-color', 'rgb(235, 228, 251)');
    await expect(page.locator('aside')).toHaveCount(0);
    await page.screenshot({ path: `test-results/${testInfo.project.name}-empty.png` });
    await page.getByRole('textbox', { name: '질문 입력' }).fill('삼성전자 주가 분석');
    await expect(send).toBeEnabled();
    await expect(send).toHaveCSS('background-color', 'rgb(212, 194, 249)');
    await page.getByRole('textbox', { name: '질문 입력' }).press('Enter');
    await expect(page.getByRole('heading', { name: '분석 결과' })).toBeVisible();
    await expect(page.locator('.markdown strong')).toHaveText('삼성전자');
    await expect(page.locator('.user-message > div')).toHaveCSS('background-color', 'rgb(235, 228, 251)');
    await expect(page.locator('.markdown')).toHaveCSS('background-color', 'rgb(250, 250, 250)');
    await page.screenshot({ path: `test-results/${testInfo.project.name}-answer.png` });
    await page.getByRole('button', { name: '새 대화' }).click();
    await expect(page.locator('.user-message')).toHaveCount(0);
});

test('typing, stop spinner, no duplicate sends and send again', async ({ page }) => {
    let finishChat;
    let finishStop;
    let requests = 0;
    await page.route('**/api/chat', async route => {
        requests += 1;
        if (requests === 1) {
            await new Promise(resolve => { finishChat = resolve; });
            await route.fulfill({ json: { status: 'stopped' } }).catch(() => {});
        } else {
            await route.fulfill({ json: { status: 'completed', answer: '새로운 분석 결과입니다.' } });
        }
    });
    await page.route('**/api/chat/*/stop', async route => {
        await new Promise(resolve => { finishStop = resolve; });
        await route.fulfill({ json: { status: 'stopped' } });
    });
    const input = page.getByRole('textbox', { name: '질문 입력' });
    await input.fill('현대차 분석');
    await input.press('Enter');
    await expect(page.getByRole('status', { name: '응답 생성 중' })).toBeVisible();
    await expect(page.locator('.typing-indicator span').first()).toHaveCSS('animation-name', 'typing');
    await expect(page.getByRole('button', { name: '새 대화' })).toBeDisabled();
    await input.fill('다음 질문');
    await input.press('Enter');
    expect(requests).toBe(1);
    await page.getByRole('button', { name: '응답 중지', exact: true }).click();
    const stopping = page.getByRole('button', { name: '응답 중지 중' });
    await expect(stopping).toBeDisabled();
    await expect(stopping.locator('svg')).toHaveCSS('animation-name', 'spin');
    await expect.poll(() => Boolean(finishStop)).toBe(true);
    finishStop();
    await expect(page.getByText('응답을 중지했습니다.')).toBeVisible();
    finishChat();
    await expect(page.getByRole('button', { name: '질문 전송' })).toBeEnabled();
    await input.press('Enter');
    await expect(page.getByText('새로운 분석 결과입니다.')).toBeVisible();
    expect(requests).toBe(2);
});

test('errors recover and Shift+Enter does not submit', async ({ page }) => {
    let requests = 0;
    await page.route('**/api/chat', route => {
        requests += 1;
        return route.fulfill({ status: 409, json: { detail: '다른 분석을 처리 중입니다.' } });
    });
    const input = page.getByRole('textbox', { name: '질문 입력' });
    await input.fill('첫 줄');
    await input.press('Shift+Enter');
    await expect(input).toHaveValue('첫 줄\n');
    expect(requests).toBe(0);
    await page.getByRole('button', { name: '질문 전송' }).click();
    await expect(page.getByText('다른 분석을 처리 중입니다.')).toBeVisible();
    await input.fill('다시 질문');
    await expect(page.getByRole('button', { name: '질문 전송' })).toBeEnabled();
});

test('long Markdown scrolls above stationary composer without overflow', async ({ page }, testInfo) => {
    const answer = `## 주가 분석\n\n| 종목 | 기준일 | 종가 | 거래량 | 분석 기간 |\n|---|---|---|---|---|\n| 삼성전자 | 2026-12-03 | 100,000원 | 1,000,000주 | 최근 5거래일 |\n\n`
        + Array.from({ length: 35 }, (_, index) => `### 분석 ${index + 1}\n\n제공된 **뉴스와 주가 데이터**를 바탕으로 확인한 근거입니다.\n\n`).join('');
    await page.route('**/api/chat', route => route.fulfill({ json: { status: 'completed', answer } }));
    await page.getByRole('textbox', { name: '질문 입력' }).fill('주가와 뉴스를 분석해줘');
    await page.getByRole('button', { name: '질문 전송' }).click();
    await expect(page.getByRole('heading', { name: '분석 35', exact: true })).toBeVisible();
    const before = await page.locator('.composer').boundingBox();
    await page.locator('.thread').evaluate(element => { element.scrollTop = 0; });
    const after = await page.locator('.composer').boundingBox();
    expect(Math.abs(before.y - after.y)).toBeLessThan(1);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await page.screenshot({ path: `test-results/${testInfo.project.name}-long-answer.png` });
});

test('Markdown cannot execute HTML or JavaScript links', async ({ page }) => {
    await page.route('**/api/chat', route => route.fulfill({ json: { status: 'completed',
        answer: '<script>window.injected=true</script>\n\n[위험 링크](javascript:alert(1))\n\n**분석 결과**' } }));
    await page.getByRole('textbox', { name: '질문 입력' }).fill('보안 테스트');
    await page.getByRole('button', { name: '질문 전송' }).click();
    await expect(page.locator('.markdown strong')).toHaveText('분석 결과');
    expect(await page.evaluate(() => window.injected)).toBeUndefined();
    await expect(page.locator('.markdown a[href^="javascript:"]')).toHaveCount(0);
});
