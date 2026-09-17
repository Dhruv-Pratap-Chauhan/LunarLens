import { Link } from 'react-router-dom';
import { Layers, Cpu, Shield, ArrowRight } from 'lucide-react';

function Home() {
  return (
    <div className="animate-fade-slide-up flex flex-col gap-12 py-10">
      <section className="glass rounded-3xl p-12 text-center max-w-4xl mx-auto flex flex-col items-center gap-6">
        <h1 className="text-5xl md:text-7xl font-extrabold bg-gradient-to-br from-blue-600 to-cyan-500 bg-clip-text text-transparent">
          LunarLens
        </h1>
        <p className="text-xl text-gray-600 max-w-2xl">
          Advanced precision image registration system for Chandrayaan-2 lunar optical datasets.
        </p>
        <Link
          to="/demo"
          className="mt-4 px-8 py-4 bg-blue-600 text-white rounded-full font-semibold flex items-center gap-2 hover:bg-blue-700 transition-colors shadow-lg hover:shadow-xl"
        >
          Run Quick Demo
          <ArrowRight size={20} />
        </Link>
      </section>

      <section className="grid grid-cols-1 md:grid-cols-3 gap-6 max-w-6xl mx-auto w-full">
        <div className="glass p-8 flex flex-col gap-4">
          <div className="p-3 bg-blue-100 text-blue-600 rounded-2xl w-fit">
            <Shield size={28} />
          </div>
          <h3 className="text-xl font-bold">Sub-pixel Accuracy</h3>
          <p className="text-gray-600">
            Achieve reliable matching using hybrid feature-based techniques.
          </p>
        </div>
        <div className="glass p-8 flex flex-col gap-4">
          <div className="p-3 bg-purple-100 text-purple-600 rounded-2xl w-fit">
            <Layers size={28} />
          </div>
          <h3 className="text-xl font-bold">Multi-modal Fusion</h3>
          <p className="text-gray-600">
            Co-register images across TMC-2, OHRC, and other sensors.
          </p>
        </div>
        <div className="glass p-8 flex flex-col gap-4">
          <div className="p-3 bg-green-100 text-green-600 rounded-2xl w-fit">
            <Cpu size={28} />
          </div>
          <h3 className="text-xl font-bold">AI-Powered</h3>
          <p className="text-gray-600">
            Deep learning integration for challenging shadow and terrain conditions.
          </p>
        </div>
      </section>
    </div>
  );
}

export default Home;
