import React from 'react';

export default function Privacy() {
  return (
    <div className="max-w-3xl mx-auto py-8 animate-fade-slide-up">
      <div className="glass p-8 md:p-12 space-y-6">
        <h1 className="text-3xl font-extrabold text-gray-900 mb-6">Privacy Policy</h1>
        
        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">Local Processing Only</p>
          <p>
            LunarLens is designed as a local-first application. When you run this software, all image processing, feature extraction, and registration happens directly on your hardware (CPU, MPS, or CUDA).
          </p>
        </section>

        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">Data Storage</p>
          <p>
            Uploaded images are temporarily written to memory for processing and are immediately discarded after the homography matrix is computed. We do not store, log, or transmit any image data to external servers.
          </p>
        </section>
        
        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">Telemetry & Analytics</p>
          <p>
            This prototype does not use cookies, tracking scripts, or telemetry. It operates completely entirely offline once dependencies are downloaded.
          </p>
        </section>
      </div>
    </div>
  );
}
