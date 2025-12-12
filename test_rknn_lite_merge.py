import numpy as np
import cv2
import time
import threading
import queue
from rknnlite.api import RKNNLite
from PIL import Image, ImageDraw, ImageFont

plate_chr = "#京沪津渝冀晋蒙辽吉黑苏浙皖闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新学警港澳挂使领民航危0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"

OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = 640
CLASSES = ("plate",)


# 初始化RKNN模型
def init_rknn_model(model_path):
    rknn = RKNNLite(verbose=False)
    print(f'--> Loading RKNN model: {model_path}')
    ret = rknn.load_rknn(path=model_path)
    if ret != 0:
        print(f'Load RKNN model {model_path} failed!')
        return None

    print(f'--> Init runtime environment for {model_path}')
    ret = rknn.init_runtime()
    if ret != 0:
        print(f'Init runtime environment for {model_path} failed!')
        return None
    return rknn


# 车牌识别后处理
def decodePlate(preds):
    pre = 0
    newPreds = []
    for i in range(len(preds[0])):
        if (preds[0][i] != 0).all() and (preds[0][i] != pre).all():
            newPreds.append(preds[0][i])
        pre = preds[0][i]
    plate = ""
    for i in newPreds:
        plate += plate_chr[int(i)]
    return plate


# 在图像上添加中文文本
def cv2ImgAddText(img, text, left, top, textColor=(0, 255, 0), textSize=20):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    fontStyle = ImageFont.truetype("simsun.ttc", textSize, encoding="utf-8")
    draw.text((left, top), text, textColor, font=fontStyle)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


# YOLOv5后处理函数
def sigmoid(x):
    return x


def xywh2xyxy(x):
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def process(input, mask, anchors):
    anchors = [anchors[i] for i in mask]
    grid_h, grid_w = map(int, input.shape[0:2])
    box_confidence = sigmoid(input[..., 4])
    box_confidence = np.expand_dims(box_confidence, axis=-1)
    box_class_probs = sigmoid(input[..., 5:])
    box_xy = sigmoid(input[..., :2]) * 2 - 0.5

    col = np.tile(np.arange(0, grid_w), grid_w).reshape(-1, grid_w)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_h)
    col = col.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    row = row.reshape(grid_h, grid_w, 1, 1).repeat(3, axis=-2)
    grid = np.concatenate((col, row), axis=-1)
    box_xy += grid
    box_xy *= int(IMG_SIZE / grid_h)

    box_wh = pow(sigmoid(input[..., 2:4]) * 2, 2)
    box_wh = box_wh * anchors
    box = np.concatenate((box_xy, box_wh), axis=-1)
    return box, box_confidence, box_class_probs


def filter_boxes(boxes, box_confidences, box_class_probs):
    boxes = boxes.reshape(-1, 4)
    box_confidences = box_confidences.reshape(-1)
    box_class_probs = box_class_probs.reshape(-1, box_class_probs.shape[-1])

    _box_pos = np.where(box_confidences >= OBJ_THRESH)
    boxes = boxes[_box_pos]
    box_confidences = box_confidences[_box_pos]
    box_class_probs = box_class_probs[_box_pos]

    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score >= OBJ_THRESH)

    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    scores = (class_max_score * box_confidences)[_class_pos]
    return boxes, classes, scores


def nms_boxes(boxes, scores):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep


def yolov5_post_process(input_data):
    masks = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    anchors = [[10, 13], [16, 30], [33, 23], [30, 61], [62, 45],
               [59, 119], [116, 90], [156, 198], [373, 326]]

    boxes, classes, scores = [], [], []
    for input, mask in zip(input_data, masks):
        b, c, s = process(input, mask, anchors)
        b, c, s = filter_boxes(b, c, s)
        boxes.append(b)
        classes.append(c)
        scores.append(s)

    boxes = np.concatenate(boxes)
    boxes = xywh2xyxy(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]

        keep = nms_boxes(b, s)
        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)
    return boxes, classes, scores


def main(video_path=None):  # 新增video_path参数，None表示使用摄像头
    # 初始化模型
    rknn_detect = init_rknn_model("yolov5n.rknn")
    rknn_recognize = init_rknn_model("best.rknn")

    if rknn_detect is None or rknn_recognize is None:
        print("Failed to initialize models")
        return

    # 车牌缓存设置
    plate_cache = {}
    CACHE_SIZE = 10
    valid_provinces = set(plate_chr[:31])

    # 选择输入源（视频文件或摄像头）
    if video_path:
        cap = cv2.VideoCapture(video_path)
        source_type = "video"  # 标记输入源类型
    else:
        cap = cv2.VideoCapture('/dev/video9')  # 摄像头设备
        source_type = "camera"  # 标记输入源类型

    if not cap.isOpened():
        print(f"Error: Could not open {'video file' if video_path else 'camera'}")
        return

    # 获取输入源原始分辨率
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Source info - Width: {width}, Height: {height}, FPS: {fps:.1f}")

    # 创建队列
    raw_queue = queue.Queue(maxsize=1)
    detect_queue = queue.Queue(maxsize=1)
    recognize_queue = queue.Queue(maxsize=10)
    result_queue = queue.Queue(maxsize=1)

    # 停止信号
    stop_event = threading.Event()

    # 全局帧计数器
    frame_counter = 0

    # 统一的帧读取线程（支持视频文件和摄像头）
    def read_thread():
        nonlocal frame_counter
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                print(f"End of {'video' if video_path else 'camera stream'} or error reading frame")
                stop_event.set()
                break

            frame_counter += 1
            # 只保留最新帧
            if raw_queue.full():
                try:
                    raw_queue.get_nowait()
                except queue.Empty:
                    pass
            raw_queue.put((frame_counter, frame))

    # 检测线程（与原逻辑一致，无需区分输入源）
    def detect_thread():
        while not stop_event.is_set():
            try:
                frame_id, frame = raw_queue.get(timeout=0.5)

                # 预处理（统一 resize 到模型输入尺寸）
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

                # 检测推理
                outputs = rknn_detect.inference(inputs=[np.expand_dims(img_resized, axis=0)])

                # 后处理
                input0_data = outputs[0]
                input1_data = outputs[1]
                input2_data = outputs[2]

                input0_data = input0_data.reshape([3, -1] + list(input0_data.shape[-2:]))
                input1_data = input1_data.reshape([3, -1] + list(input1_data.shape[-2:]))
                input2_data = input2_data.reshape([3, -1] + list(input2_data.shape[-2:]))

                input_data = [
                    np.transpose(input0_data, (2, 3, 0, 1)),
                    np.transpose(input1_data, (2, 3, 0, 1)),
                    np.transpose(input2_data, (2, 3, 0, 1))
                ]

                boxes, classes, scores = yolov5_post_process(input_data)

                # 存储所有检测到的车牌
                detected_plates = []

                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box
                        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                        # 确保坐标在图像范围内
                        x1 = max(0, min(x1, IMG_SIZE - 1))
                        y1 = max(0, min(y1, IMG_SIZE - 1))
                        x2 = max(0, min(x2, IMG_SIZE - 1))
                        y2 = max(0, min(y2, IMG_SIZE - 1))

                        # 裁剪ROI
                        roi = img_resized[y1:y2, x1:x2]
                        if roi.size == 0:
                            continue

                        # 计算车牌中心点作为缓存键
                        center_x = (x1 + x2) // 2
                        center_y = (y1 + y2) // 2
                        cache_key = (center_x // 5 * 5, center_y // 5 * 5)

                        detected_plates.append({
                            'box': (x1, y1, x2, y2),
                            'roi': roi,
                            'cache_key': cache_key,
                            'plate_text': None
                        })

                # 将检测结果放入队列
                detect_queue.put((frame_id, frame, detected_plates))

            except queue.Empty:
                continue

    # 识别线程
    def recognize_thread():
        while not stop_event.is_set():
            try:
                frame_id, frame, detected_plates = detect_queue.get(timeout=0.5)

                for plate_info in detected_plates:
                    x1, y1, x2, y2 = plate_info['box']
                    roi = plate_info['roi']
                    cache_key = plate_info['cache_key']

                    # 使用缓存结果
                    if cache_key in plate_cache:
                        plate_info['plate_text'] = plate_cache[cache_key]
                        continue

                    try:
                        # 预处理ROI
                        roi_resized = cv2.resize(roi, (168, 48))
                        # 识别推理
                        output = rknn_recognize.inference(inputs=[np.expand_dims(roi_resized, axis=0)])
                        input_data = np.swapaxes(output[0], 1, 2)
                        index = np.argmax(input_data, axis=1)
                        plate_text = decodePlate(index)

                        # 过滤无效结果
                        if len(plate_text) >= 1 and plate_text[0] in valid_provinces and 6 <= len(plate_text) <= 8:
                            plate_cache[cache_key] = plate_text
                            # 限制缓存大小
                            if len(plate_cache) > CACHE_SIZE:
                                del plate_cache[next(iter(plate_cache))]
                            plate_info['plate_text'] = plate_text
                    except Exception as e:
                        print(f"Recognition error: {str(e)}")
                        continue

                result_queue.put((frame_id, frame, detected_plates))

            except queue.Empty:
                continue

    # 启动线程
    read_t = threading.Thread(target=read_thread)
    detect_t = threading.Thread(target=detect_thread)
    recognize_t = threading.Thread(target=recognize_thread)

    read_t.daemon = True
    detect_t.daemon = True
    recognize_t.daemon = True

    read_t.start()
    detect_t.start()
    recognize_t.start()

    # 主线程 - 显示结果（根据输入源类型处理显示逻辑）
    frames = 0
    total_frames = 0
    start_time = time.time()
    display_fps = 0
    last_display_frame_id = 0

    try:
        while not stop_event.is_set():
            try:
                frame_id, frame, detected_plates = result_queue.get(timeout=0.5)
                total_frames += 1

                # 只处理最新帧
                if frame_id < last_display_frame_id:
                    continue
                last_display_frame_id = frame_id

                # 根据输入源类型初始化显示帧
                if source_type == "video":
                    # 视频模式：显示resize后的帧（与模型输入尺寸一致）
                    display_frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                else:
                    # 摄像头模式：显示原始尺寸帧
                    display_frame = frame.copy()

                # 绘制车牌框和文本
                for plate_info in detected_plates:
                    x1, y1, x2, y2 = plate_info['box']
                    plate_text = plate_info['plate_text']

                    # 坐标转换（仅摄像头模式需要缩放回原始分辨率）
                    if source_type == "camera":
                        scale_x = width / IMG_SIZE
                        scale_y = height / IMG_SIZE
                        draw_x1 = int(x1 * scale_x)
                        draw_y1 = int(y1 * scale_y)
                        draw_x2 = int(x2 * scale_x)
                        draw_y2 = int(y2 * scale_y)
                    else:
                        # 视频模式直接使用模型处理后的坐标
                        draw_x1, draw_y1, draw_x2, draw_y2 = x1, y1, x2, y2

                    # 绘制边框
                    cv2.rectangle(display_frame, (draw_x1, draw_y1), (draw_x2, draw_y2), (0, 255, 0), 2)

                    # 绘制文本
                    if plate_text:
                        display_frame = cv2ImgAddText(
                            display_frame,
                            plate_text,
                            draw_x1,
                            max(0, draw_y1 - 30),
                            (0, 255, 0),
                            30
                        )

                # 计算并显示FPS
                frames += 1
                if frames % 5 == 0:
                    display_fps = frames / (time.time() - start_time)
                    frames = 0
                    start_time = time.time()

                cv2.putText(display_frame, f"FPS: {display_fps:.1f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                # 显示帧
                cv2.imshow("License Plate Recognition", display_frame)

                # 按q退出
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break

            except queue.Empty:
                continue

    except KeyboardInterrupt:
        stop_event.set()
    finally:
        
        stop_event.set()
        read_t.join(timeout=1)
        detect_t.join(timeout=1)
        recognize_t.join(timeout=1)

        cap.release()
        cv2.destroyAllWindows()
        rknn_detect.release()
        rknn_recognize.release()

        # 打印
        total_time = time.time() - start_time
        avg_fps = total_frames / total_time if total_time > 0 else 0
        print(f"Total frames processed: {total_frames}")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average FPS: {avg_fps:.2f}")


if __name__ == '__main__':
    # 如需处理视频文件，例main("./test.mp4")；默认使用摄像头
    main("./test.mp4")  # 无参数时使用摄像头，传入视频路径则使用视频文件