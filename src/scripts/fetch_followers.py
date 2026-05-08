"""
微博用户粉丝数采集脚本
通过游客系统获取临时cookie + weibo.com AJAX 接口
使用 curl_cffi 模拟 Chrome TLS 指纹，降低反爬检测风险
采集发帖>=50次的活跃用户（约900个）
预计耗时：约 20-25 分钟（1.5秒/请求）

用法：直接运行 python fetch_followers.py
支持中断后续跑（自动跳过已采集的用户）
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import pandas as pd
import numpy as np
from curl_cffi import requests as cffi_requests   # TLS 指纹模拟
import time
import json
import os
import re
import random
from datetime import datetime

# === 配置 ===
INPUT_CSV = r'D:\LearningResources\毕业论文\data\clean\basic_clean_without_followers.csv'
OUTPUT_JSON = r'D:\LearningResources\毕业论文\data\user_followers_under50.json'       # 增量保存
OUTPUT_CSV  = r'D:\LearningResources\毕业论文\data\user_followers_under50.csv'        # 最终结果
MIN_POSTS = 0         # 只采集发帖>=50次的用户
REQUEST_DELAY = 1.5    # 每次请求间隔（秒）
SAVE_EVERY = 50        # 每采集N个用户保存一次
MAX_RETRIES = 3        # 单个请求最大重试次数
COOKIE_REFRESH_EVERY = 500  # 每N次请求刷新一次游客cookie

# curl_cffi 浏览器指纹选择（模拟 Chrome 120）
IMPERSONATE = "chrome120"

# verified_type 认证类别映射
VERIFIED_TYPE_MAP = {
    -1: '未认证',
    0: '个人认证(黄V)',
    1: '政府认证(蓝V)',
    2: '企业认证(蓝V)',
    3: '媒体认证(蓝V)',
    7: '微博官方',
    220: '达人认证',
}


def get_visitor_cookie(session: cffi_requests.Session) -> bool:
    """通过微博游客系统获取临时cookie（SUB/SUBP），无需登录"""
    try:
        # Step 1: 获取 visitor tid
        resp = session.post(
            'https://passport.weibo.com/visitor/genvisitor',
            data={
                'cb': 'gen_callback',
                'fp': json.dumps({
                    "os": "1", "browser": "Chrome120",
                    "fonts": "undefined", "screenInfo": "1920*1080*24",
                    "plugins": ""
                })
            },
            headers={'Referer': 'https://weibo.com/'},
            timeout=10,
            impersonate=IMPERSONATE,
        )
        match = re.search(r'gen_callback\((.*)\)', resp.text)
        if not match:
            print("  [cookie] 无法解析 genvisitor 响应")
            return False

        data = json.loads(match.group(1))
        if data.get('retcode') != 20000000:
            print(f"  [cookie] genvisitor 失败: {data}")
            return False

        tid = data['data']['tid']

        # Step 2: incarnate 获取 SUB/SUBP cookie
        inc_url = (f'https://passport.weibo.com/visitor/visitor?'
                   f'a=incarnate&t={tid}&w=2&c=095&gc=&cb=cross_domain'
                   f'&from=weibo&_rand=0.{int(time.time()*1000)}')
        resp2 = session.get(inc_url, headers={'Referer': 'https://weibo.com/'}, timeout=10, impersonate=IMPERSONATE)
        match2 = re.search(r'cross_domain\((.*)\)', resp2.text)
        if not match2:
            print("  [cookie] 无法解析 incarnate 响应")
            return False

        data2 = json.loads(match2.group(1))
        if data2.get('retcode') != 20000000:
            print(f"  [cookie] incarnate 失败: {data2}")
            return False

        sub = data2['data'].get('sub')
        subp = data2['data'].get('subp')
        if sub:
            session.cookies.set('SUB', sub, domain='.weibo.com')
        if subp:
            session.cookies.set('SUBP', subp, domain='.weibo.com')

        print(f"  [cookie] 游客cookie获取成功 (curl_cffi + {IMPERSONATE})")
        return True

    except Exception as e:
        print(f"  [cookie] 错误: {e}")
        return False


def fetch_user_info(uid: str, session: cffi_requests.Session) -> dict:
    """通过 weibo.com AJAX 接口获取用户信息"""
    uid_str = str(int(float(uid)))
    url = f'https://weibo.com/ajax/profile/info?uid={uid_str}'

    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, headers={
                'Accept': 'application/json, text/plain, */*',
                'Referer': f'https://weibo.com/u/{uid_str}',
            }, timeout=10, impersonate=IMPERSONATE)

            if resp.status_code in (418, 403, 429, 432):
                wait = 60 * (attempt + 1)
                print(f"  [限流] HTTP {resp.status_code}, 等待 {wait}s...")
                time.sleep(wait)
                continue

            if resp.status_code == 200:
                data = resp.json()
                if data.get('ok') == 1:
                    user = data.get('data', {}).get('user', {})
                    return {
                        'uid': uid_str,
                        'screen_name': user.get('screen_name', ''),
                        'followers_count': user.get('followers_count', -1),
                        'follow_count': user.get('follow_count', -1),
                        'statuses_count': user.get('statuses_count', -1),
                        'verified': user.get('verified', False),
                        'verified_type': user.get('verified_type', -1),
                        'verified_status': VERIFIED_TYPE_MAP.get(user.get('verified_type', -1), '未知'),
                        'verified_reason': user.get('verified_reason', ''),
                        'description': user.get('description', ''),
                        'gender': user.get('gender', ''),
                        'mbrank': user.get('mbrank', 0),
                        'urank': user.get('urank', 0),
                        'status': 'ok',
                    }
                elif data.get('ok') == -100:
                    return {'uid': uid_str, 'status': 'cookie_expired', 'followers_count': -1}
                else:
                    return {
                        'uid': uid_str,
                        'status': f'api_error: {data.get("msg", str(data.get("ok")))}',
                        'followers_count': -1,
                    }
            else:
                print(f"  [HTTP {resp.status_code}] uid={uid_str}, attempt {attempt+1}")
                time.sleep(10)

        except Exception as e:
            print(f"  [错误] uid={uid_str}: {e}, attempt {attempt+1}")
            time.sleep(5)

    return {'uid': uid_str, 'status': 'failed', 'followers_count': -1}


def main():
    print(f"{'='*60}")
    print(f"微博用户粉丝数采集脚本 (curl_cffi + {IMPERSONATE})")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # 1. 读取数据，筛选活跃用户
    print("\n[1] 读取数据...")
    df = pd.read_csv(INPUT_CSV, usecols=['uid', 'personal_name'])
    user_posts = df.groupby('uid').size().reset_index(name='post_count')
    active_users = user_posts[user_posts['post_count'] >= MIN_POSTS].copy()

    uid_to_name = df.drop_duplicates('uid').set_index('uid')['personal_name'].to_dict()
    active_users['name'] = active_users['uid'].map(uid_to_name)

    print(f"    总用户数: {len(user_posts)}")
    print(f"    发帖>={MIN_POSTS}次的活跃用户: {len(active_users)}")

    # 2. 加载已有进度
    fetched = {}
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    record = json.loads(line.strip())
                    if record.get('status') == 'ok':
                        fetched[record['uid']] = record
                except:
                    pass
        print(f"    已有成功记录: {len(fetched)} 条")

    # 3. 确定待采集列表
    all_uids = [str(int(float(uid))) for uid in active_users['uid'].tolist()]
    todo_uids = [uid for uid in all_uids if uid not in fetched]
    print(f"    本次需采集: {len(todo_uids)} 个用户")

    if not todo_uids:
        print("\n所有用户已采集完毕！")
        _save_csv(fetched)
        _print_stats(fetched)
        return

    estimated_time = len(todo_uids) * REQUEST_DELAY / 3600
    print(f"    预计耗时: {estimated_time:.1f} 小时")

    # 4. 初始化 curl_cffi session + 获取游客cookie
    print("\n[2] 获取游客cookie...")
    session = cffi_requests.Session()
    if not get_visitor_cookie(session):
        print("获取游客cookie失败，请检查网络连接")
        return

    # 5. 开始采集
    print(f"\n[3] 开始采集... (Ctrl+C 可随时中断，进度会保存)\n")
    success = 0
    fail = 0
    cookie_refresh_counter = 0

    try:
        with open(OUTPUT_JSON, 'a', encoding='utf-8') as f:
            for i, uid in enumerate(todo_uids):
                # 定期刷新cookie
                cookie_refresh_counter += 1
                if cookie_refresh_counter >= COOKIE_REFRESH_EVERY:
                    print(f"  --- 刷新游客cookie ---")
                    session = cffi_requests.Session()
                    get_visitor_cookie(session)
                    cookie_refresh_counter = 0
                    time.sleep(3)

                result = fetch_user_info(uid, session)

                # 如果cookie过期，刷新后重试
                if result.get('status') == 'cookie_expired':
                    print(f"  [cookie过期] 刷新中...")
                    session = cffi_requests.Session()
                    if get_visitor_cookie(session):
                        time.sleep(2)
                        result = fetch_user_info(uid, session)
                        cookie_refresh_counter = 0

                if result.get('status') == 'ok':
                    fetched[uid] = result
                    f.write(json.dumps(result, ensure_ascii=False) + '\n')
                    f.flush()
                    success += 1
                    name = result.get('screen_name', '?')
                    fans = result.get('followers_count', -1)
                    v_status = result.get('verified_status', '未知')
                    v_mark = f'[{v_status}]' if result.get('verified') else '[未认证]'
                    print(f"  [{i+1}/{len(todo_uids)}] {v_mark:6s} {name[:15]:15s}  粉丝={fans:>10,}")
                else:
                    fail += 1
                    print(f"  [{i+1}/{len(todo_uids)}]   uid={uid} -> {result['status']}")

                # 保存CSV快照
                if (i + 1) % SAVE_EVERY == 0:
                    _save_csv(fetched)
                    remaining = (len(todo_uids) - i - 1) * REQUEST_DELAY / 60
                    print(f"  --- 进度: {i+1}/{len(todo_uids)} | "
                          f"成功{success}/失败{fail} | "
                          f"剩余约{remaining:.0f}分钟 ---")

                delay = REQUEST_DELAY + random.uniform(0, 0.8)
                time.sleep(delay)

    except KeyboardInterrupt:
        print(f"\n\n用户中断！")

    # 6. 最终保存
    _save_csv(fetched)

    print(f"\n{'='*60}")
    print(f"采集完成! 成功: {success}, 失败: {fail}, 总记录: {len(fetched)}")
    print(f"结果: {OUTPUT_CSV}")
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    _print_stats(fetched)


def _save_csv(fetched: dict):
    records = list(fetched.values())
    if records:
        pdf = pd.DataFrame(records)
        pdf.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')


def _print_stats(fetched: dict):
    ok_records = [r for r in fetched.values() if r.get('status') == 'ok' and r.get('followers_count', -1) > 0]
    if not ok_records:
        return
    fans_list = [r['followers_count'] for r in ok_records]
    arr = np.array(fans_list)
    print(f"\n粉丝数分布 (n={len(fans_list)}):")
    for p in [25, 50, 75, 90, 95, 99]:
        print(f"  P{p}: {np.percentile(arr, p):,.0f}")
    verified_count = sum(1 for r in ok_records if r.get('verified'))
    print(f"  认证用户: {verified_count} ({verified_count/len(ok_records)*100:.1f}%)")

    # 认证状态分布
    from collections import Counter
    type_counts = Counter(r.get('verified_status', '未知') for r in ok_records)
    print(f"  认证状态分布:")
    for vtype, cnt in type_counts.most_common():
        print(f"    {vtype}: {cnt} ({cnt/len(ok_records)*100:.1f}%)")

    # 大V候选统计
    for threshold in [1000, 5000, 10000, 50000, 100000]:
        n = sum(1 for f in fans_list if f >= threshold)
        print(f"  粉丝>={threshold:>7,}: {n:>5} 用户 ({n/len(fans_list)*100:.1f}%)")


if __name__ == '__main__':
    main()
