# Areyu-noi-loei-lan
Ayo 

## Gold Multi-Agent Trading System for XAUUSD

โครงการวิจัยจุดเข้าเทรดทองคำ พัฒนาต่อจาก [TradingAgents v0.7.1](https://github.com/TauricResearch/TradingAgents/tree/v0.7.1) ภายใต้ [Apache 2.0](LICENSE) ดู [คู่มือต้นฉบับ](README.upstream.md)

**สถานะงานวิจัย** รองรับการวิเคราะห์และจำลองแบบออฟไลน์ ยังไม่มีกลยุทธ์ที่ผ่านการยืนยันสำหรับส่งคำสั่งซื้อขาย ห้ามส่งคำสั่งทั้งบัญชีจริงและบัญชี Demo

- [ระบบวิเคราะห์ 7 Agent](tradingagents/graph/gold_team.py)
- [โค้ดทดสอบจุดเข้าและกฎการทดลอง](edge_lab/) รวมถึงผลตอบแทนล่วงหน้า MFE, MAE และการเปรียบเทียบกับจุดเข้าสุ่มหลังหักต้นทุน
- [ชุดทดสอบ](tests/) และ [การตรวจสอบข้อมูล XAUUSD](tradingagents/xauusd.py)

### ทดสอบแบบออฟไลน์บน Windows

ใช้ Python 3.13 x64 และ PowerShell จากโฟลเดอร์หลักของรีโป

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]" pyarrow
.\.venv\Scripts\python.exe -m pytest edge_lab --ignore=edge_lab/test_archive.py -q
```

ตัวอย่างนี้ไม่ต้องเปิด MT5 หรือใช้ API key การทดสอบย้อนหลังเต็มชุดต้องใช้ข้อมูลแยกต่างหาก โครงสร้างเดิมอ้างถึง `../gold-data/` และ `../../outputs/Research/` รีโปนี้ไม่รวมไฟล์ราคา บันทึกบัญชี ข้อมูลลับ หรือผลการทดลองในเครื่อง
