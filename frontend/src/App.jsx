import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import './index.css';

const API_URL = 'http://127.0.0.1:8000';

const statusLabels = {
  idle: 'Bezczynny',
  training: 'Trening trwa',
  complete: 'Model gotowy',
  downloading: 'Pobieranie danych',
};

function SummaryCard({ label, value, tone = 'default' }) {
  return (
    <div className={`summary-card summary-card--${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

const App = () => {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [results, setResults] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [history, setHistory] = useState([]);
  const [trainingStatus, setTrainingStatus] = useState({ status: 'idle', progress: '0%' });
  const [logs, setLogs] = useState([]);
  const canvasRef = useRef(null);
  const imageRef = useRef(null);

  useEffect(() => {
    const checkStatus = async () => {
      try {
        const [statusRes, logsRes] = await Promise.all([
          axios.get(`${API_URL}/status`),
          axios.get(`${API_URL}/logs`),
        ]);
        setTrainingStatus(statusRes.data);
        setLogs(logsRes.data.logs || []);
      } catch (error) {
        console.warn('Status check failed', error);
      }
    };

    checkStatus();
    const interval = setInterval(checkStatus, 5000);
    return () => clearInterval(interval);
  }, []);

  const resetState = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setResults(null);
  };

  const handleFileChange = (event) => {
    const file = event.target.files[0];
    if (!file) {
      return;
    }

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResults(null);
  };

  const uploadAndDetect = async () => {
    if (!selectedFile) {
      return;
    }

    setIsProcessing(true);
    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await axios.post(`${API_URL}/detect`, formData);
      setResults(response.data);

      const newHistoryItem = {
        id: Date.now(),
        filename: response.data.filename,
        violations: response.data.summary.violations,
        noHelmet: response.data.summary.no_helmet,
        noVest: response.data.summary.no_vest,
        timestamp: new Date().toLocaleTimeString(),
      };

      setHistory((prev) => [newHistoryItem, ...prev].slice(0, 6));
    } catch (error) {
      console.error('Detection failed:', error);
      alert('Nie udalo sie przetworzyc obrazu. Sprawdz, czy backend dziala na porcie 8000.');
    } finally {
      setIsProcessing(false);
    }
  };

  useEffect(() => {
    if (!results || !canvasRef.current || !imageRef.current) {
      return;
    }

    const canvas = canvasRef.current;
    const context = canvas.getContext('2d');
    const image = imageRef.current;

    canvas.width = image.clientWidth;
    canvas.height = image.clientHeight;
    context.clearRect(0, 0, canvas.width, canvas.height);

    const scaleX = canvas.width / image.naturalWidth;
    const scaleY = canvas.height / image.naturalHeight;
    context.textBaseline = 'top';

    results.detections.forEach((detection) => {
      const [x1, y1, x2, y2] = detection.bbox;
      const x = x1 * scaleX;
      const y = y1 * scaleY;
      const width = (x2 - x1) * scaleX;
      const height = (y2 - y1) * scaleY;

      const isPerson = detection.kind === 'person';
      const stroke = detection.is_violation ? '#d14343' : isPerson ? '#1f6feb' : '#1f7a45';
      const lineWidth = isPerson ? 3 : 2;
      const label = `${detection.label} ${Math.round((detection.confidence || 0) * 100)}%`;

      context.strokeStyle = stroke;
      context.lineWidth = lineWidth;
      context.strokeRect(x, y, width, height);

      context.font = '12px Arial';
      const textWidth = context.measureText(label).width;
      const textHeight = 18;
      const tagY = Math.max(4, y - textHeight - 4);

      context.fillStyle = stroke;
      context.fillRect(x, tagY, textWidth + 12, textHeight);
      context.fillStyle = '#ffffff';
      context.fillText(label, x + 6, tagY + 3);
    });
  }, [results, previewUrl]);

  const summary = results?.summary;
  const statusText = statusLabels[trainingStatus.status] || trainingStatus.status;

  return (
    <main className="app-shell">
      <section className="hero-panel">
        <div>
          <p className="eyebrow">PPE monitor</p>
          <h1>Prosty podglad detekcji kaskow i kamizelek</h1>
          <p className="hero-copy">
            Jedno miejsce do wrzucenia zdjecia, sprawdzenia naruszen i szybkiego podgladu,
            czy system wykryl osobe bez kasku albo bez kamizelki.
          </p>
        </div>

        <div className="hero-status">
          <span className={`status-pill status-pill--${trainingStatus.status}`}>{statusText}</span>
          <span>Postep treningu: {trainingStatus.progress || '0%'}</span>
        </div>
      </section>

      <section className="panel upload-panel">
        <div className="panel-heading">
          <div>
            <h2>Analiza obrazu</h2>
            <p>Wybierz jedno zdjecie i uruchom detekcje.</p>
          </div>
        </div>

        <div className="upload-row">
          <input type="file" onChange={handleFileChange} accept="image/*" />
          <div className="actions">
            <button className="button button--primary" onClick={uploadAndDetect} disabled={!selectedFile || isProcessing}>
              {isProcessing ? 'Analizowanie...' : 'Uruchom'}
            </button>
            <button className="button button--secondary" onClick={resetState}>
              Wyczysc
            </button>
          </div>
        </div>

        {summary && (
          <div className="summary-grid">
            <SummaryCard label="Osoby" value={summary.people} />
            <SummaryCard label="Naruszenia" value={summary.violations} tone={summary.violations ? 'danger' : 'ok'} />
            <SummaryCard label="Bez kasku" value={summary.no_helmet} tone={summary.no_helmet ? 'danger' : 'ok'} />
            <SummaryCard label="Bez kamizelki" value={summary.no_vest} tone={summary.no_vest ? 'danger' : 'ok'} />
          </div>
        )}

        {previewUrl ? (
          <div className="preview-layout">
            <div className="image-stage">
              <img ref={imageRef} src={previewUrl} alt="Podglad analizy" />
              <canvas ref={canvasRef} />
            </div>

            <div className="result-panel">
              <h3>Wynik</h3>
              {summary ? (
                <>
                  <p>
                    Wykryto {summary.people} {summary.people === 1 ? 'osobe' : 'osob'} i {summary.violations}{' '}
                    {summary.violations === 1 ? 'naruszenie' : 'naruszenia'}.
                  </p>
                  <p>
                    Elementy PPE: {summary.ppe_items}. Wszystkie obiekty: {summary.total}.
                  </p>
                </>
              ) : (
                <p>Obraz gotowy do analizy.</p>
              )}
            </div>
          </div>
        ) : (
          <div className="empty-state">
            <p>Brak obrazu. Dodaj plik, aby zobaczyc podglad i wynik detekcji.</p>
          </div>
        )}
      </section>

      <section className="bottom-grid">
        <div className="panel">
          <h2>Ostatnie analizy</h2>
          {history.length ? (
            <div className="history-list">
              {history.map((item) => (
                <div className="history-item" key={item.id}>
                  <strong>{item.filename}</strong>
                  <span>{item.timestamp}</span>
                  <span>
                    Naruszenia: {item.violations} | Bez kasku: {item.noHelmet} | Bez kamizelki: {item.noVest}
                  </span>
                </div>
              ))}
            </div>
          ) : (
            <p className="muted">Historia pojawi sie po pierwszym skanie.</p>
          )}
        </div>

        <div className="panel">
          <h2>Log treningu</h2>
          <div className="log-box">
            {logs.length ? logs.map((log, index) => <div key={index}>{log}</div>) : <div>Brak logow.</div>}
          </div>
        </div>
      </section>
    </main>
  );
};

export default App;
