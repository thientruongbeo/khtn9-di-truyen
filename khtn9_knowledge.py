"""Kiến thức Sinh học KHTN 9 – Kết nối tri thức: Bài 46 (Đột biến nhiễm sắc thể) và
Bài 47 (Di truyền học với con người).

Nội dung được biên soạn lại theo tinh thần chương trình (không chép nguyên văn SGK).
Hãy đối chiếu số bài, thuật ngữ và ví dụ với SGK bản in hoặc giáo viên của bạn.
Cách dùng từ: ưu tiên « người có hội chứng … » thay vì « bệnh nhân … » hay « bị … ».
"""
from __future__ import annotations

from typing import Dict, List

DISCLAIMER_SHORT = ("Công cụ học tập và mô phỏng theo tinh thần KHTN 9 (Kết nối tri thức). Kết quả không phải chẩn đoán "
                    "y khoa và không dùng để đánh giá bất kỳ người thật nào.")

DISCLAIMER_LONG = ("Chỉ xét nghiệm di truyền do cơ sở y tế thực hiện (ví dụ nhiễm sắc thể đồ – karyotype) mới xác định được "
                   "bộ nhiễm sắc thể. Nét mặt chỉ là tín hiệu rất yếu, biến thiên theo dân tộc, tuổi, giới và góc chụp.")

# ---------------------------------------------------------------------------
# Khái niệm (mỗi mục: tiêu đề, giới thiệu, danh sách (nhãn, nội dung))
# ---------------------------------------------------------------------------
CONCEPTS: List[dict] = [
    {
        "title": "Bệnh di truyền và tật di truyền",
        "intro": "Cả hai đều bắt nguồn từ đột biến, nhưng khác nhau ở cách biểu hiện ra bên ngoài.",
        "items": [
            ("Bệnh di truyền",
             "Rối loạn chức năng của các cơ quan trong cơ thể do đột biến gây ra. Ví dụ: bệnh bạch tạng — gene lặn nằm "
             "trên nhiễm sắc thể thường làm cơ thể không tạo đủ sắc tố melanin nên da, tóc và mắt nhạt màu."),
            ("Tật di truyền",
             "Bất thường về hình thái cơ thể do đột biến gây ra (thường cùng với tác động của môi trường), hay thấy ngay "
             "từ khi sinh. Ví dụ: tật hở khe môi, hàm — môi hoặc vòm miệng có khe hở, ảnh hưởng đến ăn uống và phát âm."),
            ("Phân biệt nhanh",
             "Bệnh nói về chức năng (cơ quan hoạt động không bình thường); tật nói về hình dạng (cấu trúc cơ thể bất "
             "thường). Một số hội chứng nhiễm sắc thể có cả hai kiểu biểu hiện."),
        ],
    },
    {
        "title": "Đột biến nhiễm sắc thể (Bài 46)",
        "intro": "Là những biến đổi về cấu trúc hoặc số lượng nhiễm sắc thể (NST). Thường có hại vì làm thay đổi cùng lúc "
                 "nhiều gene.",
        "items": [
            ("Nguyên nhân",
             "Tác nhân vật lí (tia phóng xạ, tia tử ngoại…), tác nhân hoá học (một số hoá chất độc), một số virus và rối "
             "loạn quá trình trao đổi chất trong tế bào."),
            ("Đột biến cấu trúc NST",
             "Mất đoạn: mất một đoạn NST (ví dụ hội chứng mèo kêu). Lặp đoạn: một đoạn NST lặp lại một hay nhiều lần. "
             "Đảo đoạn: một đoạn bị đứt, quay 180° rồi gắn lại. Chuyển đoạn: một đoạn NST chuyển sang vị trí khác hoặc "
             "sang NST không tương đồng."),
            ("Đột biến số lượng NST",
             "Lệch bội: thay đổi số lượng ở một hay vài cặp NST — thể ba (2n+1, ví dụ hội chứng Down) hoặc thể một "
             "(2n−1, ví dụ hội chứng Turner). Đa bội: tăng cả bộ NST (3n, 4n…), thường gặp ở thực vật, ví dụ dưa hấu "
             "không hạt 3n."),
            ("Cơ chế thường gặp",
             "Rối loạn phân li của NST trong giảm phân tạo giao tử thừa hoặc thiếu một NST (n+1 hoặc n−1). Giao tử bất "
             "thường kết hợp với giao tử bình thường (n) cho hợp tử 2n+1 hoặc 2n−1."),
        ],
    },
    {
        "title": "Di truyền học với con người (Bài 47)",
        "intro": "Nghiên cứu di truyền ở người khó hơn ở sinh vật thí nghiệm (không thể lai theo ý muốn, ít con, thế hệ dài) "
                 "nên cần những phương pháp riêng.",
        "items": [
            ("Phả hệ",
             "Theo dõi sự di truyền của một tính trạng qua nhiều thế hệ trong một dòng họ để xác định tính trạng trội hay "
             "lặn, do gene trên NST thường hay NST giới tính."),
            ("Nghiên cứu trẻ đồng sinh",
             "So sánh các cặp đồng sinh cùng trứng (cùng kiểu gene) và khác trứng để biết một tính trạng chịu ảnh hưởng "
             "của gene hay của môi trường nhiều hơn."),
            ("Nghiên cứu tế bào (karyotype)",
             "Quan sát số lượng và hình dạng NST của một người để phát hiện đột biến NST."),
        ],
    },
    {
        "title": "Di truyền học tư vấn",
        "intro": "Giúp cá nhân và gia đình hiểu nguy cơ bệnh, tật di truyền để quyết định phù hợp về hôn nhân, sinh con và "
                 "chăm sóc.",
        "items": [
            ("Công cụ",
             "Phả hệ gia đình; karyotype và xét nghiệm DNA; chẩn đoán trước sinh (siêu âm, chọc ối, sinh thiết gai "
             "nhau); sàng lọc sơ sinh."),
            ("Lời khuyên phòng ngừa",
             "Tránh kết hôn gần huyết thống; hạn chế sinh con khi tuổi mẹ cao; hạn chế tiếp xúc tác nhân gây đột biến "
             "(phóng xạ, hoá chất độc, thuốc lá, rượu); khám sức khỏe trước hôn nhân và khám thai định kì."),
            ("Sàng lọc khác chẩn đoán",
             "Sàng lọc chỉ cho biết nguy cơ cao hay thấp. Chẩn đoán xác định cần xét nghiệm di truyền do cơ sở y tế thực "
             "hiện (ví dụ karyotype)."),
        ],
    },
]

# ---------------------------------------------------------------------------
# Hội chứng / bệnh / tật trong bài học
# ---------------------------------------------------------------------------
ENTRY_ORDER = ["down", "turner", "cri_du_chat", "albinism", "cleft"]

ENTRIES: Dict[str, dict] = {
    "down": {
        "short": "Hội chứng Down",
        "name": "Hội chứng Down (thể ba nhiễm sắc thể số 21)",
        "category": "Đột biến số lượng NST — lệch bội (thể ba, 2n+1)",
        "kind": "chromosome",
        "karyotype": "47,XX,+21 hoặc 47,XY,+21",
        "karyo_case": "trisomy21",
        "summary": "Mỗi tế bào có 3 NST số 21 thay vì 2 nên có 47 NST. Các gene trên NST 21 có số bản sao nhiều hơn bình "
                   "thường, làm thay đổi quá trình phát triển của cơ thể.",
        "chromosome": [
            "Phần lớn (khoảng 95%) là thể ba hoàn chỉnh do NST 21 không phân li trong giảm phân.",
            "Một số ít do chuyển đoạn liên quan NST 21, hoặc là thể khảm (chỉ một phần tế bào có 3 NST 21).",
        ],
        "gene": ["Không phải do một gene đột biến mà do dư cả một NST, nên nhiều gene trên NST 21 hoạt động «dư liều»."],
        "face": ["Khe mắt hơi xếch lên, hai mắt cách xa nhau, có nếp da ở góc mắt trong",
                 "Sống mũi thấp, mặt tương đối phẳng và tròn",
                 "Miệng nhỏ, lưỡi dày thường thè ra"],
        "body": ["Cổ ngắn, gáy rộng và phẳng",
                 "Tầm vóc thấp, bàn tay và ngón tay ngắn, trương lực cơ yếu",
                 "Chậm phát triển trí tuệ ở mức độ khác nhau"],
        "limits": "Nhiều nét mặt kể trên (khe mắt xếch nhẹ, nếp góc mắt, sống mũi thấp) cũng gặp ở người không có hội "
                  "chứng, nhất là ở nhiều nhóm dân tộc châu Á. Vì vậy không thể kết luận từ khuôn mặt.",
        "inheritance": "Thường phát sinh ngẫu nhiên, không do cha mẹ làm gì sai; khả năng tăng dần theo tuổi mẹ. Dạng "
                       "chuyển đoạn đôi khi do cha hoặc mẹ mang chuyển đoạn cân bằng nên cần tư vấn di truyền.",
        "diagnosis": "Trước sinh: siêu âm và xét nghiệm máu mẹ (kể cả NIPT) chỉ cho biết nguy cơ; chẩn đoán xác định bằng "
                     "karyotype từ tế bào ối hoặc gai nhau. Sau sinh: karyotype từ mẫu máu.",
        "support": "Can thiệp sớm, giáo dục phù hợp và chăm sóc y tế giúp người có hội chứng Down phát triển, học tập, "
                   "làm việc và hòa nhập cộng đồng.",
    },
    "turner": {
        "short": "Hội chứng Turner",
        "name": "Hội chứng Turner (45,X)",
        "category": "Đột biến số lượng NST — lệch bội ở cặp NST giới tính (thể một, 2n−1)",
        "kind": "chromosome",
        "karyotype": "45,X (còn viết là XO)",
        "karyo_case": "turner",
        "summary": "Chỉ có 1 NST giới tính X (không có NST X hoặc Y thứ hai), tổng cộng 45 NST. Người có hội chứng này có "
                   "kiểu hình nữ.",
        "chromosome": [
            "Thiếu một NST giới tính do rối loạn phân li trong giảm phân của cha hoặc mẹ.",
            "Một số trường hợp là thể khảm (có cả dòng tế bào 45,X và 46,XX) hoặc bất thường cấu trúc NST X.",
        ],
        "gene": ["Thiếu bản sao của một số gene trên NST X cần cho sự phát triển (chiều cao, buồng trứng…)."],
        "face": ["Cằm nhỏ, hơi lùi", "Khe mắt có thể xếch xuống, mí mắt hơi sụp", "Tai đặt thấp — các nét này thường kín đáo"],
        "body": ["Tầm vóc thấp",
                 "Cổ ngắn, có thể có nếp da hai bên cổ; ngực rộng",
                 "Tuyến vú và buồng trứng kém phát triển: thường không có kinh nguyệt tự nhiên và khó có con tự nhiên",
                 "Trí tuệ thường trong giới hạn bình thường"],
        "limits": "Dấu hiệu chính nằm ở chiều cao, cổ, ngực và phát triển giới tính — khuôn mặt chỉ cho tín hiệu rất yếu. "
                  "Nhiều trường hợp chỉ được phát hiện khi dậy thì muộn.",
        "inheritance": "Thường phát sinh ngẫu nhiên, không di truyền từ cha mẹ.",
        "diagnosis": "Karyotype từ mẫu máu xác định 45,X hoặc thể khảm; có thể nghi ngờ từ siêu âm thai hoặc khi trẻ thấp "
                     "bé, dậy thì chậm.",
        "support": "Điều trị nội tiết do bác sĩ chuyên khoa chỉ định (hormone tăng trưởng, estrogen) cùng theo dõi tim và "
                   "thận giúp cải thiện chiều cao và quá trình dậy thì.",
    },
    "cri_du_chat": {
        "short": "Hội chứng mèo kêu",
        "name": "Hội chứng mèo kêu (Cri-du-chat, mất đoạn 5p)",
        "category": "Đột biến cấu trúc NST — mất đoạn",
        "kind": "chromosome",
        "karyotype": "46,XX,del(5p) hoặc 46,XY,del(5p)",
        "karyo_case": "del5p",
        "summary": "Mất một đoạn ở cánh ngắn (p) của NST số 5. Số lượng NST vẫn là 46 nhưng thiếu một đoạn mang nhiều gene. "
                   "Tên gọi xuất phát từ tiếng khóc the thé giống tiếng mèo kêu của trẻ sơ sinh.",
        "chromosome": [
            "Đoạn bị mất dài ngắn khác nhau nên mức độ biểu hiện khác nhau giữa từng người.",
            "Là ví dụ điển hình của đột biến mất đoạn trong phần đột biến cấu trúc NST.",
        ],
        "gene": ["Mất đoạn kéo theo mất nhiều gene nằm trên đoạn đó."],
        "face": ["Mặt tròn, đầu nhỏ", "Hai mắt cách xa nhau, khe mắt có thể xếch xuống",
                 "Cằm nhỏ, tai đặt thấp (các nét này thay đổi theo tuổi)"],
        "body": ["Tiếng khóc the thé như mèo kêu ở trẻ sơ sinh", "Trương lực cơ yếu", "Chậm phát triển trí tuệ và vận động"],
        "limits": "Dấu hiệu đặc trưng nhất là tiếng khóc và thường mất dần khi lớn — không thể thấy trên ảnh; nét mặt cũng "
                  "thay đổi theo tuổi.",
        "inheritance": "Hầu hết phát sinh ngẫu nhiên; một số ít do cha hoặc mẹ mang chuyển đoạn cân bằng.",
        "diagnosis": "Karyotype có thể không thấy đoạn mất rất nhỏ nên thường bổ sung FISH hoặc microarray (CMA).",
        "support": "Can thiệp sớm (vận động, ngôn ngữ), giáo dục phù hợp và theo dõi y tế giúp trẻ phát triển tốt nhất có thể.",
    },
    "albinism": {
        "short": "Bệnh bạch tạng",
        "name": "Bệnh bạch tạng",
        "category": "Bệnh di truyền — đột biến gene lặn trên NST thường",
        "kind": "gene",
        "karyotype": "46,XX hoặc 46,XY (bình thường)",
        "karyo_case": "normal",
        "summary": "Cơ thể không tổng hợp được (đủ) sắc tố melanin nên da, tóc, lông và mắt nhạt màu.",
        "chromosome": ["Bộ NST bình thường (46) — đột biến chỉ ở mức gene nên không thấy được bằng karyotype."],
        "gene": ["Do gene lặn (a) trên NST thường: người có bệnh mang kiểu gene aa; bố mẹ thường mang gene (Aa) nhưng "
                 "không biểu hiện bệnh.",
                 "Bố mẹ đều có kiểu gene Aa: xác suất sinh con có bệnh là 1/4 ở mỗi lần sinh."],
        "face": ["Da, tóc, lông mày rất nhạt màu; mắt nhạt màu"],
        "body": ["Mắt nhạy cảm với ánh sáng, thị lực giảm", "Da dễ bị cháy nắng"],
        "limits": "Màu da, tóc trong ảnh phụ thuộc ánh sáng, máy ảnh và đặc điểm tự nhiên của từng người, nên không thể suy "
                  "ra bạch tạng từ độ sáng của ảnh.",
        "inheritance": "Di truyền gene lặn trên NST thường theo quy luật phân li của Mendel.",
        "diagnosis": "Khám lâm sàng (da, tóc, mắt) và xét nghiệm gene khi cần.",
        "support": "Bảo vệ da và mắt khỏi nắng (quần áo, kính râm, kem chống nắng), khám mắt định kì.",
    },
    "cleft": {
        "short": "Tật hở khe môi, hàm",
        "name": "Tật hở khe môi, hàm",
        "category": "Tật di truyền — bất thường hình thái bẩm sinh",
        "kind": "gene",
        "karyotype": "Thường bình thường (có thể đi kèm trong một số hội chứng)",
        "karyo_case": "normal",
        "summary": "Môi trên và/hoặc vòm miệng có khe hở từ khi sinh, gây khó bú, ăn uống và phát âm.",
        "chromosome": ["Thường không do đột biến số lượng NST, nhưng có thể gặp trong một số hội chứng di truyền."],
        "gene": ["Do nhiều yếu tố phối hợp: đột biến gene và tác động của môi trường khi mang thai (hút thuốc, uống rượu, "
                 "một số thuốc, dinh dưỡng kém…)."],
        "face": ["Khe hở ở môi trên (một hoặc hai bên) và/hoặc vòm miệng"],
        "body": ["Khó bú, dễ sặc", "Nói giọng mũi, phát âm khó nghe; dễ viêm tai giữa"],
        "limits": "Có thể phát hiện qua siêu âm thai. Khám thai định kì và tránh thuốc lá, rượu trong thai kì giúp giảm các "
                  "nguy cơ từ môi trường.",
        "inheritance": "Có thể gặp ở nhiều người trong một gia đình; nguy cơ phụ thuộc cả gene và môi trường.",
        "diagnosis": "Siêu âm thai hoặc nhìn thấy ngay sau khi sinh.",
        "support": "Phẫu thuật tạo hình sớm và phục hồi chức năng ngôn ngữ cho kết quả tốt ở hầu hết trẻ.",
    },
}

# Chú thích sơ đồ karyotype
KARYO_CAPTION = {
    "normal": "Bộ NST người bình thường: 22 cặp NST thường và 1 cặp NST giới tính (XX hoặc XY), tổng 46 NST.",
    "trisomy21": "Thể ba NST 21: nhóm số 21 có 3 NST (NST thừa tô màu hổ phách) — tổng 47 NST.",
    "turner": "Hội chứng Turner: chỉ có 1 NST X (khung nét đứt là NST giới tính còn thiếu) — tổng 45 NST.",
    "del5p": "Mất đoạn 5p: một NST số 5 bị ngắn ở cánh ngắn (khung nét đứt là đoạn đã mất) — vẫn là 46 NST.",
}

# ---------------------------------------------------------------------------
# Bước tiếp theo sau một kết quả sàng lọc mô phỏng
# ---------------------------------------------------------------------------
NEXT_STEPS = {
    "common": [
        "Đây là mô phỏng học tập: kết quả không nói gì về bộ nhiễm sắc thể của bất kỳ người thật nào.",
        "Nếu có lo ngại thật về sự phát triển hoặc sức khỏe của bản thân hay người thân, hãy đến khám bác sĩ nhi khoa "
        "hoặc chuyên khoa di truyền y học.",
        "Chuyên gia tư vấn di truyền sẽ hỏi tiền sử gia đình (phả hệ), khám lâm sàng và chỉ định xét nghiệm phù hợp.",
        "Xét nghiệm nhiễm sắc thể đồ (karyotype) trên mẫu máu cho biết số lượng và cấu trúc NST — đây mới là cách xác "
        "định hội chứng NST.",
    ],
    "down": "Với nghi ngờ hội chứng Down, karyotype còn phân biệt được thể ba hoàn chỉnh, thể khảm hay chuyển đoạn — điều "
            "này ảnh hưởng đến nguy cơ tái phát trong gia đình.",
    "turner": "Với nghi ngờ hội chứng Turner, bác sĩ thường kết hợp đo chiều cao, khám cổ – ngực – dậy thì, siêu âm tim và "
              "thận cùng karyotype (đôi khi phải phân tích nhiều tế bào để phát hiện thể khảm).",
    "cri_du_chat": "Đoạn mất ở NST 5 có thể rất nhỏ nên karyotype đôi khi không thấy; bác sĩ có thể chỉ định thêm FISH "
                   "hoặc microarray (CMA).",
    "typical": "Không có nhóm tham chiếu nào nổi trội. Điều này cũng không loại trừ gì trong đời thực, vì nét mặt không "
               "phản ánh đầy đủ bộ NST.",
}

# ---------------------------------------------------------------------------
# Giới hạn & đạo đức (tab cuối)
# ---------------------------------------------------------------------------
ABOUT_SECTIONS: List[dict] = [
    {
        "title": "Công cụ này là gì",
        "items": [
            "Một công cụ mô phỏng để học bài đột biến NST và di truyền người: tra cứu kiến thức, đo hình học khuôn mặt "
            "và thử «sàng lọc» trên hồ sơ mô phỏng.",
            "Khuôn mặt trong phòng thí nghiệm là sơ đồ vẽ từ tham số, không phải ảnh người thật.",
            "Mô hình được huấn luyện trên dữ liệu do chương trình tự sinh từ các hồ sơ tham chiếu giả định — không có dữ "
            "liệu bệnh nhân và các con số không phải số liệu y khoa.",
        ],
    },
    {
        "title": "Vì sao ứng dụng không chấm điểm hội chứng trên ảnh người thật",
        "items": [
            "Không có dữ liệu y khoa đã được kiểm chứng để huấn luyện hay đánh giá, nên mọi «điểm» trên ảnh thật sẽ chỉ là "
            "con số tùy ý.",
            "Nét mặt biến thiên rất nhiều theo dân tộc, tuổi, giới, góc chụp, biểu cảm và ánh sáng. Ví dụ khe mắt hơi xếch "
            "và nếp góc mắt là biến thể bình thường ở nhiều người châu Á, nên công cụ tự chế rất dễ gán nhầm.",
            "Gắn nhãn tình trạng di truyền cho một con người từ khuôn mặt có thể gây kỳ thị, bắt nạt, lo sợ vô cớ hoặc chủ "
            "quan sai.",
            "Chỉ xét nghiệm di truyền do cơ sở y tế thực hiện mới xác định được bộ NST.",
        ],
    },
    {
        "title": "Dùng tab «Đo hình học từ ảnh» cho đúng",
        "items": [
            "Chỉ dùng ảnh của chính bạn hoặc của người đã đồng ý; không tải ảnh trẻ em hay bạn học khi chưa có sự đồng ý "
            "(và của người giám hộ).",
            "Ảnh chỉ được xử lý trong bộ nhớ trên máy của bạn, không lưu và không gửi đi đâu.",
            "Các tỉ lệ chỉ mô tả hình học của một bức ảnh; chúng không cho biết gì về nhiễm sắc thể hay sức khỏe.",
        ],
    },
    {
        "title": "Cách nói tôn trọng",
        "items": [
            "Nói «người có hội chứng Down», không nói «bệnh nhân Down» hay «bị Down».",
            "Mô tả đặc điểm cơ thể một cách trung tính; đặc điểm di truyền không quyết định giá trị hay khả năng của một người.",
        ],
    },
    {
        "title": "Sàng lọc khác chẩn đoán",
        "items": [
            "Sàng lọc (siêu âm, xét nghiệm máu mẹ, NIPT…) cho biết nguy cơ cao hay thấp. Khi nguy cơ cao, cần chẩn đoán "
            "xác định bằng xét nghiệm di truyền như karyotype.",
            "Khi bệnh hiếm, ngay cả xét nghiệm sàng lọc tốt vẫn cho nhiều kết quả dương tính giả — hãy thử phần «Vì sao "
            "sàng lọc không phải chẩn đoán» trong phòng thí nghiệm.",
        ],
    },
]
