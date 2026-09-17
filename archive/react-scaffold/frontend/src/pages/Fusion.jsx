import React, { useState } from 'react';
import { runFusion } from '../utils/api';
import ResultsPanel from '../components/ResultsPanel';
import LoadingAnimation from '../components/LoadingAnimation';
import { Layers } from 'lucide-react';

export default function Fusion() {
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);
  const [activeSensor, setActiveSensor] = useState('ohrc');

  const handleRun = async () => {
    setLoading(true);
    setResults(null);
    setError(null);
    try {
      const data = await runFusion();
      setResults(data);
    } catch (err) {
      setError(err.message || 'Fusion failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="animate-fade-slide-up max-w-6xl mx-auto space-y-8">
      <div className="text-center max-w-3xl mx-auto mb-8">
        <h1 className="text-3xl font-extrabold text-gray-900 mb-4">Multi-Sensor Fusion</h1>
        <p className="text-gray-600">
          This mode independently co-registers OHRC (0.25m), TMC-2 (5m), and IIRS (80m) onto a single coordinate basemap, demonstrating extreme scale invariance.
        </p>
      </div>

      {!results && !loading && (
        <div className="flex justify-center">
          <button
            onClick={handleRun}
            className="inline-flex items-center gap-2 px-10 py-4 bg-gradient-to-r from-purple-600 to-blue-500 hover:from-purple-500 hover:to-blue-400 text-white rounded-xl font-bold text-lg shadow-lg hover:shadow-purple-500/30 transition-all hover:-translate-y-0.5"
          >
            <Layers size={22} />
            Run Fusion Pipeline
          </button>
        </div>
      )}

      {loading && (
        <div className="glass mt-8 p-12">
          <LoadingAnimation />
          <p className="text-center text-gray-500 text-sm mt-4">Running 3 sequential registrations (OHRC → TMC → IIRS). This takes ~15 seconds.</p>
        </div>
      )}

      {error && !loading && (
        <div className="mt-8 p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">
          <h3 className="font-bold mb-1">Fusion Failed</h3>
          <p className="text-sm">{error}</p>
        </div>
      )}

      {results && !loading && (
        <div className="space-y-6 animate-fade-slide-up">
          {/* Sensor Tabs */}
          <div className="flex justify-center gap-4">
            {[
              { id: 'ohrc', label: 'OHRC (0.25m)', color: 'blue' },
              { id: 'tmc', label: 'TMC-2 (5.0m)', color: 'emerald' },
              { id: 'iirs', label: 'IIRS (80m)', color: 'amber' }
            ].map(sensor => (
              <button
                key={sensor.id}
                onClick={() => setActiveSensor(sensor.id)}
                className={`px-6 py-3 rounded-full font-bold transition-all shadow-sm ${
                  activeSensor === sensor.id 
                    ? `bg-${sensor.color}-500 text-white shadow-${sensor.color}-500/30` 
                    : 'bg-white text-gray-600 hover:bg-gray-50'
                }`}
              >
                {sensor.label}
              </button>
            ))}
          </div>

          <ResultsPanel result={results[activeSensor]} />
        </div>
      )}
    </div>
  );
}
