def calc_average(nums):
    if not nums:
        return 0.0
    return sum(nums) / len(nums)

def parse_score(raw):
    try:
        return int(raw)
    except:  # 故意缺陷 2：裸 except 吞掉所有异常并返回魔术数字
        return -1
