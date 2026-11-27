"""自动化启动本地 Streamlit 服务并使用系统 Chrome + Selenium 截取软著说明书第 4 章全流程高清截图。"""

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

APP_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = APP_ROOT / "manual_screenshots"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 8512
URL = f"http://localhost:{PORT}"


def wait_for_server(url: str, timeout: float = 45.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit server did not start within {timeout}s at {url}")


def wait_idle(driver, extra: float = 1.2) -> None:
    time.sleep(0.6)
    for _ in range(90):
        running = driver.find_elements(By.CSS_SELECTOR, '[data-testid="stStatusWidget"]')
        if not running:
            break
        time.sleep(0.5)
    time.sleep(extra)


def click_xpath(driver, xpath: str, timeout: float = 20.0) -> None:
    el = WebDriverWait(driver, timeout).until(EC.presence_of_element_located((By.XPATH, xpath)))
    driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", el)
    time.sleep(0.25)
    try:
        el.click()
    except Exception:
        driver.execute_script("arguments[0].click();", el)


def scroll_to_xpath(driver, xpath: str, offset_px: int = -72) -> None:
    el = WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.XPATH, xpath)))
    driver.execute_script(
        """
        const el = arguments[0];
        const offset = arguments[1];
        let p = el.parentElement;
        while (p) {
            const st = getComputedStyle(p);
            if ((st.overflowY === 'auto' || st.overflowY === 'scroll') && p.scrollHeight > p.clientHeight + 20) {
                const topDiff = el.getBoundingClientRect().top - p.getBoundingClientRect().top;
                p.scrollTop = Math.max(0, p.scrollTop + topDiff + offset);
                return;
            }
            p = p.parentElement;
        }
        el.scrollIntoView({block: 'start'});
        """,
        el,
        offset_px,
    )
    time.sleep(0.55)


def scroll_main_to_bottom(driver) -> None:
    driver.execute_script(
        """
        const candidates = [
            document.querySelector('section[data-testid="stMain"]'),
            document.querySelector('[data-testid="stAppViewContainer"]'),
            document.documentElement
        ];
        for (const el of candidates) {
            if (el && el.scrollHeight > el.clientHeight + 20) {
                el.scrollTop = el.scrollHeight;
            }
        }
        """
    )
    time.sleep(0.55)


def scroll_main_to_top(driver) -> None:
    driver.execute_script(
        """
        const candidates = [
            document.querySelector('section[data-testid="stMain"]'),
            document.querySelector('[data-testid="stAppViewContainer"]'),
            document.documentElement
        ];
        for (const el of candidates) {
            if (el) el.scrollTop = 0;
        }
        window.scrollTo(0, 0);
        """
    )
    time.sleep(0.45)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_ROOT / "app.py"),
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
            "--server.fileWatcherType",
            "none",
        ],
        cwd=str(APP_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    driver = None
    try:
        wait_for_server(URL)
        print(f"Streamlit ready at {URL}")

        opts = Options()
        opts.binary_location = CHROME_PATH
        opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1440,1020")
        opts.add_argument("--force-device-scale-factor=2")
        opts.add_argument("--lang=zh-CN")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--no-sandbox")
        opts.add_experimental_option("prefs", {"translate": {"enabled": False}})

        driver = webdriver.Chrome(options=opts)
        driver.get(URL)
        WebDriverWait(driver, 30).until(
            EC.presence_of_element_located((By.XPATH, '//*[contains(text(), "地铁隧道混凝土裂缝识别与量化检测系统")]'))
        )
        wait_idle(driver, 2.0)

        # 图1：系统初始主界面（单图检测）
        driver.save_screenshot(str(OUT_DIR / "fig01_home.png"))
        print("Saved fig01_home.png")

        # 图2：展开左侧“使用说明”与“评定规范”
        click_xpath(driver, '//section[@data-testid="stSidebar"]//summary[.//*[contains(text(), "使用说明")]]')
        time.sleep(0.3)
        click_xpath(driver, '//section[@data-testid="stSidebar"]//summary[.//*[contains(text(), "评定规范")]]')
        time.sleep(0.5)
        driver.save_screenshot(str(OUT_DIR / "fig02_sidebar_guide_norm.png"))
        print("Saved fig02_sidebar_guide_norm.png")

        # 收起侧边栏折叠项
        click_xpath(driver, '//section[@data-testid="stSidebar"]//summary[.//*[contains(text(), "使用说明")]]')
        click_xpath(driver, '//section[@data-testid="stSidebar"]//summary[.//*[contains(text(), "评定规范")]]')
        time.sleep(0.3)

        # 图3：展开“工程信息”录入表单
        click_xpath(driver, '//summary[.//*[contains(text(), "工程信息")]]')
        time.sleep(0.5)
        driver.save_screenshot(str(OUT_DIR / "fig03_engineering_form.png"))
        print("Saved fig03_engineering_form.png")

        # 收起工程信息表单
        click_xpath(driver, '//summary[.//*[contains(text(), "工程信息")]]')
        time.sleep(0.3)

        # 图4：导入隧道衬砌图像并预览（选择内置样例 5：多管片拼接综合场景）
        selectboxes = driver.find_elements(By.CSS_SELECTOR, 'div[data-testid="stSelectbox"]')
        selectboxes[-1].click()
        time.sleep(0.4)
        click_xpath(driver, '//li[@role="option" and contains(., "样例 5")]')
        wait_idle(driver, 1.5)
        driver.save_screenshot(str(OUT_DIR / "fig04_image_preview.png"))
        print("Saved fig04_image_preview.png")

        # 图5：调整左侧检测参数（示例切换隧道纵轴方向）
        click_xpath(driver, '//section[@data-testid="stSidebar"]//label[.//*[contains(text(), "竖直")]]')
        wait_idle(driver, 0.8)
        driver.save_screenshot(str(OUT_DIR / "fig05_params_config.png"))
        print("Saved fig05_params_config.png")

        # 切回“水平”作为标准演示
        click_xpath(driver, '//section[@data-testid="stSidebar"]//label[.//*[contains(text(), "水平")]]')
        wait_idle(driver, 0.8)

        # 图6：点击“开始检测”，展示综合状态等级评定卡片与核心指标
        click_xpath(driver, '//button[.//*[contains(text(), "开始检测")]]')
        WebDriverWait(driver, 90).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".status-card"))
        )
        wait_idle(driver, 1.5)
        scroll_to_xpath(driver, '//*[contains(@class, "status-card")]', offset_px=-85)
        driver.save_screenshot(str(OUT_DIR / "fig06_detection_summary.png"))
        print("Saved fig06_detection_summary.png")

        # 图7：滚动至“检测结果”——阶段对比图 2×2 卡片网格（完整露出 4 卡与图例）
        scroll_to_xpath(driver, '//*[contains(@class, "sec-title") and contains(text(), "检测结果")]', offset_px=-58)
        time.sleep(0.6)
        driver.save_screenshot(str(OUT_DIR / "fig07_four_stage.png"))
        print("Saved fig07_four_stage.png")

        # 图8：切换至“裂缝标注图”标签页（完整露出整个标注卡片）
        click_xpath(driver, '//button[@role="tab" and contains(., "裂缝标注图")]')
        time.sleep(0.8)
        scroll_to_xpath(driver, '//*[contains(@class, "sec-title") and contains(text(), "检测结果")]', offset_px=-58)
        driver.save_screenshot(str(OUT_DIR / "fig08_annotated_image.png"))
        print("Saved fig08_annotated_image.png")

        # 图9：切换至“量化明细表”标签页
        click_xpath(driver, '//button[@role="tab" and contains(., "量化明细表")]')
        time.sleep(0.8)
        scroll_to_xpath(driver, '//*[contains(@class, "sec-title") and contains(text(), "检测结果")]', offset_px=-58)
        driver.save_screenshot(str(OUT_DIR / "fig09_quant_table.png"))
        print("Saved fig09_quant_table.png")

        # 图10：切换至“分布统计”标签页并滚到底部完整露出“分布统计”+“导出成果”4个下载按钮
        click_xpath(driver, '//button[@role="tab" and contains(., "分布统计")]')
        time.sleep(0.9)
        scroll_main_to_bottom(driver)
        driver.save_screenshot(str(OUT_DIR / "fig10_stats_and_export.png"))
        print("Saved fig10_stats_and_export.png")

        # 图11：点击“重置参数”与“清空”恢复初始状态
        scroll_main_to_top(driver)
        click_xpath(driver, '//button[contains(., "重置参数")]')
        wait_idle(driver, 0.8)
        click_xpath(driver, '//button[contains(., "清空")]')
        wait_idle(driver, 1.0)
        scroll_main_to_top(driver)
        driver.save_screenshot(str(OUT_DIR / "fig11_reset_clear.png"))
        print("Saved fig11_reset_clear.png")

        # 图12：切换至“批量检测”模式初始界面
        click_xpath(driver, '//section[@data-testid="stSidebar"]//label[contains(., "批量检测")]')
        wait_idle(driver, 1.2)
        scroll_main_to_top(driver)
        driver.save_screenshot(str(OUT_DIR / "fig12_batch_home.png"))
        print("Saved fig12_batch_home.png")

        # 图13：批量检测选择“内置样例集 (6 张)”并展示输出内容勾选
        click_xpath(driver, '//label[contains(., "内置样例集")]')
        wait_idle(driver, 1.0)
        scroll_main_to_top(driver)
        driver.save_screenshot(str(OUT_DIR / "fig13_batch_ready.png"))
        print("Saved fig13_batch_ready.png")

        # 图14：点击“开始批量检测”并等待全部完成，截汇总 KPI 与逐图汇总表
        click_xpath(driver, '//button[contains(., "开始批量检测")]')
        WebDriverWait(driver, 150).until(
            EC.presence_of_element_located((By.XPATH, '//button[contains(., "下载批量检测结果")]'))
        )
        wait_idle(driver, 1.2)
        scroll_main_to_bottom(driver)
        driver.save_screenshot(str(OUT_DIR / "fig14_batch_summary.png"))
        print("Saved fig14_batch_summary.png")

        # 图15：切换至“裂缝明细”标签页并显示底部“下载批量检测结果 (ZIP)”按钮
        click_xpath(driver, '//button[@role="tab" and contains(., "裂缝明细")]')
        time.sleep(0.8)
        scroll_main_to_bottom(driver)
        driver.save_screenshot(str(OUT_DIR / "fig15_batch_details_zip.png"))
        print("Saved fig15_batch_details_zip.png")

        print("ALL 15 SCREENSHOTS CAPTURED SUCCESSFULLY!")
    finally:
        if driver is not None:
            driver.quit()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
