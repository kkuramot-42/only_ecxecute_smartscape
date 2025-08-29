import os
import subprocess
import uuid
import time
import json
from flask import Flask, request, render_template, jsonify, Response, url_for

app = Flask(__name__)
UPLOAD_FOLDER = 'sessions'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

app.config['SERVER_NAME'] = '127.0.0.1:5000'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(os.path.join('static', 'results'), exist_ok=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    if 'image1' not in request.files or 'image2' not in request.files:
        return jsonify({'error': '画像が2つ選択されていません。'}), 400

    image1 = request.files['image1']
    image2 = request.files['image2']

    session_id = str(uuid.uuid4())
    session_path = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
    os.makedirs(session_path, exist_ok=True)

    image1_filename = "image1" + os.path.splitext(image1.filename)[1]
    image2_filename = "image2" + os.path.splitext(image2.filename)[1]
    image1.save(os.path.join(session_path, image1_filename))
    image2.save(os.path.join(session_path, image2_filename))

    return jsonify({'session_id': session_id})

@app.route('/stream/<session_id>')
def stream(session_id):
    def generate():
        with app.app_context():
            session_path = os.path.join(app.config['UPLOAD_FOLDER'], session_id)
            static_results_path = os.path.join('static', 'results', session_id)
            os.makedirs(static_results_path, exist_ok=True)

            img_files = [f for f in os.listdir(session_path) if f.startswith('image')]
            img1_filename = next((f for f in img_files if f.startswith('image1')), None)
            img2_filename = next((f for f in img_files if f.startswith('image2')), None)

            if not img1_filename or not img2_filename:
                yield "event: error\ndata: {\"details\": \"セッション画像が見つかりません。\"}\n\n"
                return

            input_files_to_ignore = {img1_filename, img2_filename}
            
            try:
                current_script_name = os.path.basename(__file__)
                python_scripts = [
                    f for f in os.listdir(BASE_DIR) 
                    if f.endswith('.py') and f != current_script_name
                ]
                
                commands = [
                    ['python', os.path.join(BASE_DIR, script), img1_filename, img2_filename]
                    for script in python_scripts
                ]
            except Exception as e:
                yield f"event: error\ndata: {json.dumps({'details': f'スクリプトの検索中にエラーが発生しました: {e}'})}\n\n"
                return

            sub_env = os.environ.copy()
            sub_env["PYTHONIOENCODING"] = "utf-8"

            processed_files = set()

            for cmd in commands:
                try:
                    script_name = os.path.basename(cmd[1])
                    yield f"event: message\ndata: {script_name} を実行中...\n\n"
                    
                    result = subprocess.run(
                        cmd, check=True, cwd=session_path, capture_output=True, text=True, 
                        encoding='utf-8', errors='ignore', env=sub_env
                    )
                    
                    for line in result.stdout.splitlines():
                        yield f"event: log\ndata: {line}\n\n"

                    new_files_found = False
                    for filename in os.listdir(session_path):
                        if filename.endswith(('.png', '.jpg', '.jpeg')) and filename not in processed_files and filename not in input_files_to_ignore:
                            new_files_found = True
                            src_path = os.path.join(session_path, filename)
                            dest_path = os.path.join(static_results_path, filename)
                            os.rename(src_path, dest_path)
                            
                            relative_path = f'results/{session_id}/{filename}'
                            absolute_url = url_for('static', filename=relative_path, _external=True)
                            yield f"event: new_image\ndata: {absolute_url}\n\n"

                            processed_files.add(filename)
                            time.sleep(0.1)
                    
                    if not new_files_found:
                        yield f"event: message\ndata: -> {script_name} では新しい画像は生成されませんでした。\n\n"

                except subprocess.CalledProcessError as e:
                    error_details = (e.stdout or "") + (e.stderr or "")
                    error_message_data = {
                        "script": os.path.basename(cmd[1]),
                        "details": error_details
                    }
                    yield f"event: error\ndata: {json.dumps(error_message_data)}\n\n"
                    break
            
            yield "event: done\ndata: 全ての処理が完了しました。\n\n"

    return Response(generate(), mimetype='text/event-stream')

if __name__ == '__main__':
    app.run(debug=True)