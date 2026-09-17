import React from 'react';

export default function Terms() {
  return (
    <div className="max-w-3xl mx-auto py-8 animate-fade-slide-up">
      <div className="glass p-8 md:p-12 space-y-6">
        <h1 className="text-3xl font-extrabold text-gray-900 mb-6">Terms of Service</h1>
        
        <div className="p-4 bg-blue-50 border border-blue-100 rounded-lg text-blue-800 text-sm mb-6">
          <strong>Notice:</strong> This software is a prototype developed for the ISRO Smart India Hackathon 2026.
        </div>
        
        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">1. Nature of the Software</p>
          <p>
            LunarLens is a research prototype demonstrating multi-modal image registration techniques. It is provided "as is" without warranty of any kind, express or implied.
          </p>
        </section>

        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">2. Not for Operational Use</p>
          <p>
            The generated homographies, alignments, and coordinate mappings are experimental. This software must not be used for actual spacecraft navigation, critical mission planning, or operational targeting.
          </p>
        </section>
        
        <section className="space-y-3 text-gray-700 leading-relaxed">
          <p className="font-semibold text-gray-900">3. ISRO Data Rights</p>
          <p>
            The sample datasets included (OHRC, TMC-2, IIRS) are the property of the Indian Space Research Organisation (ISRO) and are provided under the PRADAN data sharing guidelines for hackathon use only.
          </p>
        </section>
      </div>
    </div>
  );
}
