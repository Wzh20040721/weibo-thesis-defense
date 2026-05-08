import os
import httpx
import asyncio
from typing import List, Dict, Any, Optional, Tuple
import logging
import random
import csv
import parsel
import re
import urllib.parse
from datetime import datetime, timedelta, date, time

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("weibo_crawler_httpx.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# 添加从 process.py 导入的时间处理函数
def process_time_str(time_str: str) -> datetime:
    """这段代码是用来解析微博的时间字段的
         1. 处理 年、月、日、时、分
         2. 处理 分钟前，小时前，这里不处理秒前

    Args:
        time_str (str): 微博时间字段

    Returns:
        datatime: 返回时间字段
    """
    datetime_now = datetime.now()

    if "年" in time_str:
        year = re.search(r"(\d{4})年", time_str).group(1)
    else:
        year = datetime_now.year
    if "月" in time_str:
        month = re.search(r"(\d{1,2})月", time_str).group(1)
    else:
        month = datetime_now.month
    if "日" in time_str:
        day = re.search(r"(\d{1,2})日", time_str).group(1)
    else:
        day = datetime_now.day
    if ":" in time_str:
        hour = re.search(r"(\d{1,2}):", time_str).group(1)
        minute = re.search(r":(\d{1,2})", time_str).group(1)
    else:
        hour = datetime_now.hour
        minute = datetime_now.minute

    datetime_now = datetime(int(year), int(month), int(day), int(hour), int(minute))

    if "分钟前" in time_str:
        minute_before = re.search(r"(\d+)分钟前", time_str).group(1)
        datetime_now = datetime_now - timedelta(minutes=int(minute_before))
    if "小时前" in time_str:
        hour_before = re.search(r"(\d+)小时前", time_str).group(1)
        datetime_now = datetime_now - timedelta(hours=int(hour_before))

    return datetime_now


# 从 parse_list_html.py 导入的解析函数
def custom_validate_call(func):
    """装饰器，用于验证和记录函数调用"""

    def wrapper(*args, **kwargs):
        try:
            result = func(*args, **kwargs)
            return result
        except Exception as e:
            logger.error(f"Error in {func.__name__}: {str(e)}")
            return None

    return wrapper


@custom_validate_call
def get_mid(select: parsel.Selector) -> Optional[str]:
    """获取微博的mid"""
    mid = select.xpath("//div[@mid]/@mid").get()
    return mid


@custom_validate_call
def get_uid(select: parsel.Selector) -> Optional[str]:
    """获取微博的uid"""
    uid = select.xpath("//a[@nick-name]/@href").get()
    if uid is None:
        return None
    else:
        uid = re.search(r"/(\d+)/?", uid).group(1)
        return uid


@custom_validate_call
def get_mblogid(select: parsel.Selector) -> Optional[str]:
    """获取微博的mblogid"""
    mblogid = select.xpath('//div[@class="from"]/a[1]/@href').get()
    if mblogid is None:
        return None
    else:
        mblogid = re.search(r"/(\w+)\?", mblogid).group(1)
        return mblogid


@custom_validate_call
def get_personal_name(select: parsel.Selector) -> Optional[str]:
    """获取微博的个人名称"""
    personal_name = select.xpath("//a[@nick-name]/@nick-name").get()
    return personal_name


@custom_validate_call
def get_personal_href(select: parsel.Selector) -> Optional[str]:
    """获取微博的个人主页"""
    personal_href = select.xpath("//a[@nick-name]/@href").get()
    if personal_href is None:
        return None
    else:
        return "https:" + personal_href


def get_weibo_href(select: parsel.Selector) -> Optional[str]:
    """获取微博的链接"""
    weibo_href = select.xpath('//div[@class="from"]/a[1]/@href').get()
    if weibo_href is None:
        return None
    else:
        return "https:" + weibo_href


@custom_validate_call
def get_publish_time(select: parsel.Selector) -> Optional[str]:
    """获取微博的发布时间"""
    publish_time_str = select.xpath('//div[@class="from"]/a[1]/text()').get()
    if publish_time_str is None:
        return publish_time_str
    else:
        publish_time = process_time_str(publish_time_str).strftime("%Y-%m-%d %H:%M:%S")
        return publish_time


@custom_validate_call
def get_content_from(select: parsel.Selector) -> Optional[str]:
    """获取微博的发送设备"""
    content_from = select.xpath('//div[@class="from"]/a[2]/text()').get()
    return content_from


@custom_validate_call
def get_content_all(select: parsel.Selector) -> Optional[str]:
    """获取微博的内容"""
    content_all = select.xpath('string(//p[@node-type="feed_list_content_full"])').get()
    if content_all:
        content_all = re.sub(r"\n[ \t]+", "\n", content_all)
        content_all = re.sub(r"(?<!\n)\n(?!\n)", "", content_all)
        content_all = re.sub(r"[ \t]*收起d[ \t]*", "", content_all)

    content_show = select.xpath('string(//p[@node-type="feed_list_content"])').get()
    if content_show:
        content_show = re.sub(r"\n[ \t]+", "\n", content_show)
        content_show = re.sub(r"(?<!\n)\n(?!\n)", "", content_show)

    content_final = content_all if content_all else content_show
    if content_final:
        content_final = content_final.replace("\u200b", "").strip()
        content_final = re.sub(r"[ \t]*\n+[ \t]*", "\n\n", content_final)
        return content_final
    return None


@custom_validate_call
def get_retweet_num(select: parsel.Selector) -> Optional[int]:
    """获取微博的转发数量"""
    retweet_num = select.xpath('string(//div[@class="card-act"]/ul[1]/li[1])').get()
    if retweet_num:
        retweet_num = re.findall(r"\d+", retweet_num)
        return int(retweet_num[0]) if retweet_num else 0
    else:
        return None


@custom_validate_call
def get_comment_num(select: parsel.Selector) -> Optional[int]:
    """获取微博的评论数量"""
    comment_num = select.xpath('string(//div[@class="card-act"]/ul[1]/li[2])').get()
    if comment_num:
        comment_num = re.findall(r"\d+", comment_num)
        return int(comment_num[0]) if comment_num else 0
    else:
        return None


@custom_validate_call
def get_star_num(select: parsel.Selector) -> Optional[int]:
    """获取微博的点赞数量"""
    star_num = select.xpath('string(//div[@class="card-act"]/ul[1]/li[3])').get()
    if star_num:
        star_num = re.findall(r"\d+", star_num)
        return int(star_num[0]) if star_num else 0
    else:
        return None


class WeiboHttpxCrawler:
    def __init__(self):
        # 更丰富的User-Agent选择
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/105.0.0.0 Safari/537.36 Edg/105.0.1343.33',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.1 Safari/605.1.15',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36 Edg/134.0.0.0'
        ]

        # 使用您提供的cookies
        self.cookies = {
    "XSRF-TOKEN":"rQZ8XCLK-iqtk52KGzd10Yjh",
    "SCF":"AsedP7-VapfYqbY7KMHq14D-jcsksp0sWbraZEOht2g9i_0yzMvXzt4C56FOLP6pcAQ3Gic2mlOYe6UfKk77ixg.",
    "SUB":"_2A25Eibl2DeRhGeFO7lcY8y_MzD-IHXVn5rS-rDV8PUNbmtAYLVGjkW9NQXXHoI3E9helz3je7s0GtGe8VqjOKRiV",
    "SUBP":"0033WrSXqPxfM725Ws9jqgMF55529P9D9W5570fBL5B-6P9ADIQoBnoK5JpX5KzhUgL.FoM7SK-4e027S0e2dJLoIppki--NiKy8iKyFi--ciK.4i-iWi--ci-zfi-24",
    "ALF":"02_1773491750",
    "WBPSESS":"jOoN7hYY9SeHAEQ3HeiL0tUzsfIfjP4TiSYkb7KurmpmKcwN7ucEOq0l_bgoQcM4_7pmgs7XDi9Gc3alIEiuS6gOievS0QuGrjqzETAOW07N9j7tae-alVVntASDFywEj9QnCTxH9Kt0UWHANHn3hg=="
}


        # httpx客户端配置
        self.client = httpx.Client(
            timeout=30.0,
            follow_redirects=True
        )

    def generate_weibo_url(self, keyword: str, start_time: str, end_time: str) -> str:
        """生成微博搜索URL

        Args:
            keyword (str): 搜索关键词
            start_time (str): 开始时间，格式为 "YYYY-MM-DD-HH"
            end_time (str): 结束时间，格式为 "YYYY-MM-DD-HH"

        Returns:
            str: 生成的URL
        """
        base_url = "https://s.weibo.com/weibo"
        params = {
            "q": keyword,
            "scope": "ori",  # 原创微博
            "suball": "1",
            "timescope": f"custom:{start_time}:{end_time}",
            "Refer": "g"
        }
        encoded_params = urllib.parse.urlencode(params)
        return f"{base_url}?{encoded_params}"

    def generate_peak_hours_urls(self, keyword: str, start_date: datetime, end_date: datetime) -> List[Tuple[str, str]]:
        """生成指定日期范围内每天上午10-11点和下午18-19点的URL

        Args:
            keyword (str): 搜索关键词
            start_date (datetime): 开始日期
            end_date (datetime): 结束日期

        Returns:
            List[Tuple[str, str]]: 每个元素为(时间描述, URL)的元组列表
        """
        urls = []
        current_date = start_date.date()

        while current_date <= end_date.date():
            date_str = current_date.strftime("%Y-%m-%d")

            # 上午10-11点
            morning_start = f"{date_str}-10"
            morning_time = datetime.combine(current_date, time(10, 00))
            morning_end = f"{date_str}-11"
            morning_url = self.generate_weibo_url(keyword, morning_start, morning_end)
            if morning_time >= start_date:
                urls.append((f"{date_str} 10:00-11:00", morning_url))

            # 下午18-19点
            evening_start = f"{date_str}-18"
            evening_time = datetime.combine(end_date.date(), time(19, 00))
            evening_end = f"{date_str}-19"
            evening_url = self.generate_weibo_url(keyword, evening_start, evening_end)
            if end_date >= evening_time:
                urls.append((f"{date_str} 18:00-19:00", evening_url))

            # 移动到下一天
            current_date += timedelta(days=1)

        return urls

    def save_urls_to_csv(self, urls: List[Tuple[str, str]], filename: str) -> None:
        """将URL保存到CSV文件

        Args:
            urls (List[Tuple[str, str]]): 每个元素为(时间描述, URL)的元组列表
            filename (str): 输出文件名
        """
        logger.info(f"保存 {len(urls)} 个URL到 {filename}")

        with open(filename, 'a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if not os.path.exists(filename):
                writer.writeheader()
                writer.writerow(['Time Range', 'URL'])
            for time_range, url in urls:
                writer.writerow([time_range, url])

        logger.info(f"URL已保存到 {filename}")

    def get_random_user_agent(self) -> str:
        """随机选择一个User-Agent"""
        return random.choice(self.user_agents)

    def get_random_delay(self, min_sec: float = 1.0, max_sec: float = 5.0) -> float:
        """生成随机延迟时间"""
        return random.uniform(min_sec, max_sec)

    async def fetch_page(self, url: str) -> Optional[str]:
        """获取页面内容，加入随机延迟和重试机制，处理JavaScript重定向"""
        logger.info(f"正在获取页面: {url}")

        headers = {
            'User-Agent': self.get_random_user_agent(),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Connection': 'keep-alive',
            'Referer': 'https://s.weibo.com/',
            'Upgrade-Insecure-Requests': '1'
        }

        # 添加随机延迟，模拟真实用户访问
        await asyncio.sleep(self.get_random_delay())

        retries = 3
        for attempt in range(retries):
            try:
                async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
                    response = await client.get(
                        url,
                        headers=headers,
                        cookies=self.cookies
                    )
                    response.raise_for_status()

                    html_content = response.text

                    # 检查是否包含JavaScript重定向
                    redirect_match = re.search(r'location\.replace\("([^"]+)"\)', html_content)
                    if redirect_match:
                        redirect_url = redirect_match.group(1)
                        logger.info(f"检测到JavaScript重定向，重定向URL: {redirect_url}")

                        # 等待一下再进行重定向请求
                        await asyncio.sleep(self.get_random_delay(2.0, 5.0))

                        # 获取重定向页面
                        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as redirect_client:
                            redirect_response = await redirect_client.get(
                                redirect_url,
                                headers=headers,
                                cookies=self.cookies
                            )
                            redirect_response.raise_for_status()
                            html_content = redirect_response.text
                            logger.info(f"成功获取重定向页面内容")

                    # 仿人类行为：随机延迟
                    await asyncio.sleep(self.get_random_delay(2.0, 7.0))

                    logger.info(f"成功获取页面 (尝试 {attempt + 1}/{retries})")
                    return html_content

            except httpx.HTTPStatusError as e:
                logger.warning(f"HTTP错误: {e.response.status_code} - {url}")
                if e.response.status_code == 429:  # Too Many Requests
                    logger.warning("请求过多，等待更长时间...")
                    await asyncio.sleep(60 + random.uniform(10, 30))  # 长时间等待

            except httpx.RequestError as e:
                logger.error(f"请求错误 (尝试 {attempt + 1}/{retries}): {str(e)}")

            # 重试前等待，每次等待时间递增
            await asyncio.sleep((attempt + 1) * 5 + random.uniform(1, 5))

        logger.error(f"在 {retries} 次尝试后无法获取页面: {url}")
        return None

    def parse_page(self, html: str, start_time=None, end_time=None) -> List[Dict[str, Any]]:
        """使用parse_list_html.py中的解析函数解析页面内容"""
        if not html:
            logger.warning("HTML内容为空，无法解析")
            return []

        logger.info("开始解析页面...")

        # 创建一个空列表来存储结果
        lst = []

        # 使用parsel进行解析
        select = parsel.Selector(html)

        # 检查是否有错误提示（无搜索结果）
        error_list = select.xpath('//*[@id="pl_feedlist_index"]//div[@class="m_error"]').get()
        if error_list:
            logger.info("本页无搜索结果")
            return lst

        # 获取所有微博项
        div_list = select.xpath('//*[@id="pl_feedlist_index"]//div[@action-type="feed_list_item"]').getall()
        logger.info(f"找到 {len(div_list)} 条微博")

        # 如果未指定时间范围，则使用默认范围
        if start_time is None:
            start_time = datetime(1970, 1, 1)
        if end_time is None:
            end_time = datetime.now()

        # 逐条解析微博
        for div_string in div_list:
            try:
                div_select = parsel.Selector(div_string)

                # 提取信息
                item = {
                    "mid": get_mid(div_select),
                    "uid": get_uid(div_select),
                    "mblogid": get_mblogid(div_select),
                    "personal_name": get_personal_name(div_select),
                    "personal_href": get_personal_href(div_select),
                    "weibo_href": get_weibo_href(div_select),
                    "publish_time": get_publish_time(div_select),
                    "content_from": get_content_from(div_select),
                    "content_all": get_content_all(div_select),
                    "retweet_num": get_retweet_num(div_select),
                    "comment_num": get_comment_num(div_select),
                    "star_num": get_star_num(div_select),
                }

                # 验证必要字段
                if not item["publish_time"] or not item["content_all"]:
                    logger.warning(f"微博缺少必要字段，跳过: {item.get('mid', 'Unknown')}")
                    continue

                # 检查微博发布时间是否在指定范围内
                try:
                    item_publish_time = datetime.strptime(item["publish_time"], "%Y-%m-%d %H:%M:%S")
                    # start_time = datetime.combine(start_time,time(10,00,00))
                    # end_time = datetime.combine(end_time,time(19,00,00))
                    if start_time <= item_publish_time <= end_time:
                        lst.append(item)
                        logger.info(f"成功添加一条数据: 作者={item['personal_name']}, ID={item['mid']}")
                    else:
                        logger.debug(f"微博发布时间不在范围内，跳过: {item['publish_time']}")
                except Exception as e:
                    logger.error(f"处理发布时间时出错: {e}")
                    continue

            except Exception as e:
                logger.error(f"解析微博项时出错: {e}")
                continue

        logger.info(f"页面解析完成，共获取 {len(lst)} 条数据")
        return lst

    def find_next_page_url(self, html: str) -> Optional[str]:
        """查找下一页的URL"""
        select = parsel.Selector(html)
        next_page = select.xpath('//a[@class="next"]').get()

        if next_page:
            href = select.xpath('//a[@class="next"]/@href').get()
            if href:
                next_url = href
                if not next_url.startswith('http'):
                    next_url = 'https://s.weibo.com' + next_url
                # 修复URL中的特殊字符
                if '%C3%97cope' in next_url:
                    next_url = next_url.replace('%C3%97cope', '&timescope')
                elif '×cope' in next_url:
                    next_url = next_url.replace('×cope', '&timescope')
                logger.info(f"找到下一页: {next_url}")
                return next_url

        logger.info("没有找到下一页")
        return None

    async def crawl_url(self, url: str, max_pages: int = 5, start_time=None, end_time=None) -> List[Dict[str, Any]]:
        """爬取单个URL及其分页"""
        logger.info(f"开始爬取URL: {url}")
        all_posts = []
        page_count = 0
        current_url = url

        # 设置默认的时间范围
        if start_time is None:
            start_time = datetime(1970, 1, 1)
        if end_time is None:
            end_time = datetime.now()

        while current_url and page_count < max_pages:
            page_count += 1
            logger.info(f"正在爬取第 {page_count} 页")

            html = await self.fetch_page(current_url)
            if not html:
                logger.warning(f"无法获取页面内容，停止爬取: {current_url}")
                break

            # 解析当前页面
            posts = self.parse_page(html, start_time, end_time)
            if posts:
                all_posts.extend(posts)
                logger.info(f"当前页面获取到 {len(posts)} 条数据")
            else:
                logger.info("当前页面未获取到数据，考虑停止爬取")
                # 如果是因为超出了时间范围，可能需要停止爬取
                # 这里暂时继续，以防有些微博的发布时间不连续

            # 查找下一页
            next_url = self.find_next_page_url(html)
            if not next_url:
                logger.info("没有更多页面了")
                break

            current_url = next_url

            # 仿人类行为：页面间随机等待
            await asyncio.sleep(self.get_random_delay(3.0, 10.0))

        logger.info(f"URL爬取完成，总共获取 {len(all_posts)} 条数据")
        return all_posts

    async def crawl(self, keyword: str = None, urls: List[str] = None, max_pages_per_url: int = 5, start_time=None,
                    end_time=None, start_date=None, end_date=None) -> List[Dict[str, Any]]:
        """爬取所有URL或生成并爬取指定日期范围的URL

        Args:
            keyword (str, optional): 搜索关键词，与start_date和end_date一起使用时生成URL
            urls (List[str], optional): 要爬取的URL列表
            max_pages_per_url (int): 每个URL最多爬取的页数
            start_time (datetime, optional): 微博发布的开始时间过滤
            end_time (datetime, optional): 微博发布的结束时间过滤
            start_date (date, optional): 生成URL的开始日期
            end_date (date, optional): 生成URL的结束日期

        Returns:
            List[Dict[str, Any]]: 所有爬取到的微博数据
        """
        all_posts = []

        # 格式化时间范围
        if isinstance(start_time, str):
            start_time = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
        if isinstance(end_time, str):
            end_time = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")

        # 如果提供了日期范围和关键词，生成URL
        if keyword and start_date and end_date:
            logger.info(f"根据日期范围 {start_date} 到 {end_date} 和关键词 '{keyword}' 生成URL")
            time_urls = self.generate_peak_hours_urls(keyword, start_date, end_date)
            urls = [url for _, url in time_urls]

            # 保存生成的URL到CSV
            self.save_urls_to_csv(time_urls, "generated_weibo_urls.csv")
            logger.info(f"生成了 {len(urls)} 个URL，已保存到 generated_weibo_urls.csv")

        if not urls:
            logger.warning("没有提供URL，也无法生成URL")
            return all_posts

        for url in urls:
            posts = await self.crawl_url(url, max_pages_per_url, start_time, end_time)
            self.save_to_csv(posts,
                             f'weibo_posts_{keyword}_{start_date.strftime("%Y%m%d")}_{end_date.strftime("%Y%m%d")}.csv')
            all_posts.extend(posts)

            # 仿人类行为：URL之间随机等待更长时间
            await asyncio.sleep(self.get_random_delay(5.0, 15.0))

        logger.info(f"爬取完成，总共获取 {len(all_posts)} 条数据")
        return all_posts

    def save_to_csv(self, data: List[Dict[str, Any]], filename: str) -> None:
        """保存数据到CSV文件"""
        if not data:
            logger.warning("没有数据可以保存！")
            return

        logger.info(f"准备保存 {len(data)} 条数据到 {filename}")

        # 动态检测所有可能的字段
        all_fields = set()
        for post in data:
            all_fields.update(post.keys())

        fieldnames = list(all_fields)

        # 检查文件是否存在，决定是否写入表头
        file_exists = os.path.isfile(filename)
        with open(filename, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            for post in data:
                writer.writerow(post)
                logger.debug(f"已保存一条数据: {post.get('personal_name', 'Unknown')}")
        logger.info(f"数据已保存到 {filename}")




async def main():
    crawler = WeiboHttpxCrawler()

    # 两种方式:
    # 1. 从CSV文件读取URL
    # 2. 自动生成指定日期范围内的URL

    use_generated_urls = True  # 切换为False则从CSV文件读取URL
    start_date = datetime(2015, 12, 13, 10, 00)  # 起始日期
    end_date = datetime(2016, 1, 1, 19, 00)  # 结束日期

    if use_generated_urls:
        # 设置搜索关键词和日期范围
        keyword = "人工智能"

        try:
            # 生成并爬取URL
            posts = await crawler.crawl(
                keyword=keyword,
                start_date=start_date,
                end_date=end_date,
                max_pages_per_url=50,
                start_time=start_date,
                end_time=end_date
            )

            # 保存结果
            if posts:
                logger.info("项目运行结束")
                # crawler.save_to_csv(posts, f'weibo_posts_{keyword}_{start_date.strftime("%Y%m%d")}_{end_date.strftime("%Y%m%d")}.csv')
            else:
                logger.warning("未获取到任何数据")

        except Exception as e:
            logger.error(f"生成和爬取URL时出错: {str(e)}")

    else:
        # 从CSV文件读取URL
        urls = []
        try:
            with open('../trash/weibo_urls.csv', 'r', encoding='utf-8') as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    urls.append(row['URL'])

            if not urls:
                logger.warning("没有找到任何URL")
                return

            logger.info(f"从CSV文件中读取了 {len(urls)} 个URL")

            # 爬取URL
            posts = await crawler.crawl(
                urls=urls,
                max_pages_per_url=50,
                start_time=start_date,
                end_time=end_date
            )

            # 保存结果
            if posts:
                logger.info("数据成功爬取并实现增量保存")
            else:
                logger.warning("未获取到任何数据")

        except FileNotFoundError:
            logger.error("找不到weibo_urls.csv文件")
        except Exception as e:
            logger.error(f"运行过程中出错: {str(e)}")


if __name__ == '__main__':
    asyncio.run(main())